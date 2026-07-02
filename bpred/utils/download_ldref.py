#!/usr/bin/env python3
"""Download the prebuilt bpred LD reference (bpred_ldref) from Hugging Face.

This fetches the *runtime* LD reference the models consume -- snps.parquet plus
the 22 windowed per-chromosome LD blocks -- packaged as a single ZIP64,
uncompressed (ZIP_STORED) archive, and unpacks it into {ld_dir}/bpred_ldref.
It replaces the slow, Google-Drive-backed build path (download_ldpred2_ldref ->
build_bpred_ldref.{R,py}) for everyone who just wants to *run* bpred. That
build path remains the way to *reproduce* the LD reference from the published
LDpred2 hm3_plus reference (and download_ldpred2_ldref is still needed for the LDpred2-auto
baseline).

The transfer goes through huggingface_hub.hf_hub_download, which handles the CDN
redirect, resumable streaming, retries, and HF's own LFS-sha256 integrity check,
and picks up HF_TOKEN from the environment for gated/private access. On top of
that we re-verify the archive against a pinned sha256 (provenance: the file on
the Hub is exactly the archive our build produces) before extracting.

Usage:
  python -m bpred.utils.download_ldref                 # download + extract
  python -m bpred.utils.download_ldref --force         # refetch over an existing LD reference
  python -m bpred.utils.download_ldref --zip a.zip     # use a local archive, no download
  python -m bpred.utils.download_ldref --revision REV  # track a different commit/tag/branch

Source: https://huggingface.co/datasets/bkorpan/bpred_ldref
"""
import argparse
import hashlib
import os
import shutil
import tempfile
import zipfile

from bpred.core import config

HF_REPO = "bkorpan/bpred_ldref"
# Pinned to an immutable commit so a later re-upload to main can't silently
# change what we fetch (it would also trip the sha256 check below, but pinning
# avoids the surprise entirely). Pass --revision main / a tag to track something
# else; bump this when publishing a new archive.
HF_REVISION = "19ef7e1bbe115d25a2913a335c0d9659e5a170b6"
ARCHIVE_NAME = "bpred_ldref.zip"
# sha256 of ARCHIVE_NAME. The build is byte-reproducible within a fixed
# environment (deterministic prune, np.savez, and pack_ldref's fixed ZIP
# metadata), so a plain rebuild hashes identically; the hash changes only when
# the inputs or build logic change. Regenerate and bump it then (and a differing
# toolchain -- numpy/BLAS/R versions, CPU arch -- could also shift it).
ARCHIVE_SHA256 = "dc068176b88302f070f0bb44c689c649bf4a38da2fbf846bb852c049a94c8237"

N_CHROMS = 22


def _ldref_present(ldref_dir):
    """True if a complete LD reference (snps.parquet + all 22 block files) is in place."""
    if not os.path.exists(os.path.join(ldref_dir, "snps.parquet")):
        return False
    return all(os.path.exists(os.path.join(ldref_dir, "blocks", f"chr{c}.npz"))
               for c in range(1, N_CHROMS + 1))


def _sha256(path, chunk=16 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def _hf_download(repo, revision, filename, dest_dir, endpoint=None):
    """Fetch `filename` from the HF dataset `repo` into `dest_dir`, returning its path.

    local_dir keeps the archive in our staging dir (a single copy we delete after
    extraction) instead of populating the global ~/.cache/huggingface store.
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise SystemExit(
            "huggingface_hub is required to download the LD reference "
            "(pip install huggingface_hub, or pip install -r requirements.txt). "
            "Alternatively pass --zip <local archive> to skip the download.")
    return hf_hub_download(repo_id=repo, repo_type="dataset", filename=filename,
                           revision=revision, local_dir=dest_dir, endpoint=endpoint)


def _safe_extract(zip_path, dest):
    """Extract every member into dest, rejecting any path that escapes it.

    We build this archive ourselves, but a zip member name is still attacker-
    controllable in general (absolute paths, ../ traversal -- "zip slip"), so
    refuse anything that would resolve outside dest before writing. extractall
    verifies each member's CRC32 as it reads, so a corrupt download fails here.
    """
    dest = os.path.abspath(dest)
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            target = os.path.abspath(os.path.join(dest, name))
            if target != dest and not target.startswith(dest + os.sep):
                raise RuntimeError(f"unsafe path in archive: {name!r}")
        z.extractall(dest)


def main():
    ap = argparse.ArgumentParser(
        description="Download the prebuilt bpred LD reference from Hugging Face.")
    ap.add_argument("--dest", default=config.ldref_dir(),
                    help="LD reference directory to populate "
                         f"(default: {config.ldref_dir()})")
    ap.add_argument("--repo", default=HF_REPO,
                    help=f"Hugging Face dataset repo id (default: {HF_REPO})")
    ap.add_argument("--revision", default=HF_REVISION,
                    help="dataset revision: commit, tag, or branch "
                         "(default: a pinned commit)")
    ap.add_argument("--endpoint", help="HF endpoint base URL, e.g. a mirror "
                    "(also honored via the HF_ENDPOINT environment variable)")
    ap.add_argument("--zip", dest="local_zip",
                    help="use a local archive instead of downloading")
    ap.add_argument("--sha256", default=ARCHIVE_SHA256,
                    help="expected archive sha256 (pass '' to skip the check)")
    ap.add_argument("--keep-zip", action="store_true",
                    help="keep the downloaded archive (next to the LD reference dir)")
    ap.add_argument("--force", action="store_true",
                    help="refetch even if a complete LD reference is already present")
    args = ap.parse_args()

    dest = args.dest
    if not args.force and _ldref_present(dest):
        print(f"LD reference already present in {dest}, skipping (use --force to refetch).")
        return
    os.makedirs(dest, exist_ok=True)

    staging = None
    try:
        if args.local_zip:
            zip_path = args.local_zip
            if not os.path.exists(zip_path):
                raise SystemExit(f"--zip path does not exist: {zip_path}")
        else:
            # Stage the archive in a temp dir beside the LD reference so the
            # multi-GB download and hf_hub_download's bookkeeping land on the
            # same filesystem and get cleaned up together.
            staging = tempfile.mkdtemp(
                prefix=".bpred_ldref_dl_",
                dir=os.path.dirname(os.path.normpath(dest)) or ".")
            print(f"Downloading {ARCHIVE_NAME} from {args.repo} @ {args.revision[:12]} ...")
            zip_path = _hf_download(args.repo, args.revision, ARCHIVE_NAME,
                                    staging, endpoint=args.endpoint)

        if args.sha256:
            print(f"Verifying sha256 of {zip_path} ...")
            got = _sha256(zip_path)
            if got != args.sha256:
                raise SystemExit(
                    f"sha256 mismatch: got {got}, expected {args.sha256}.")

        print(f"Extracting {zip_path}\n  -> {dest}")
        _safe_extract(zip_path, dest)

        if args.keep_zip and staging is not None:
            kept = os.path.join(os.path.dirname(os.path.normpath(dest)), ARCHIVE_NAME)
            shutil.move(zip_path, kept)
            print(f"Kept archive at {kept}")
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)

    if not _ldref_present(dest):
        raise SystemExit(
            "Extraction finished but the LD reference is incomplete (missing "
            "snps.parquet or a blocks/chr*.npz). The archive may be truncated.")
    print(f"Done: LD reference ready in {dest}")


if __name__ == "__main__":
    main()
