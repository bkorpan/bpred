#!/usr/bin/env python3
"""Pack the built LD reference into the distributable archive (bpred_ldref.zip).

Produces a single ZIP64, uncompressed (ZIP_STORED) archive of snps.parquet plus
the 22 per-chromosome block files -- the artifact download_ldref.py fetches and
verifies. The archive is built *deterministically*: members are added in a fixed
order with a fixed timestamp and permission bits, so re-packing the same LD
reference content always yields a byte-identical archive (and the same sha256),
regardless of the files' on-disk mtimes. zipfile's default `write()` embeds each
file's mtime, which would otherwise change the hash on every rebuild.

Usage:
  python -m bpred.utils.pack_ldref                 # -> {ld_dir}/bpred_ldref.zip
  python -m bpred.utils.pack_ldref --out PATH
"""
import argparse
import hashlib
import os
import zipfile

from bpred.core import config

ARCHIVE_NAME = "bpred_ldref.zip"
N_CHROMS = 22
# Fixed member timestamp (the ZIP epoch) so the archive is content-reproducible.
EPOCH = (1980, 1, 1, 0, 0, 0)
CHUNK = 16 << 20


def _members(ldref_dir):
    """(arcname, path) for every LD reference file, in a fixed order."""
    yield "snps.parquet", os.path.join(ldref_dir, "snps.parquet")
    for c in range(1, N_CHROMS + 1):
        yield f"blocks/chr{c}.npz", os.path.join(ldref_dir, "blocks", f"chr{c}.npz")


def main():
    ap = argparse.ArgumentParser(description="Pack the LD reference into a "
                                 "deterministic ZIP64 archive.")
    ap.add_argument("--ldref-dir", default=config.ldref_dir(),
                    help=f"built LD reference directory (default: {config.ldref_dir()})")
    ap.add_argument("--out", default=None,
                    help="output archive path "
                         "(default: <ldref-dir>/../bpred_ldref.zip)")
    args = ap.parse_args()

    ldref = os.path.normpath(args.ldref_dir)
    out = args.out or os.path.join(os.path.dirname(ldref), ARCHIVE_NAME)
    members = list(_members(ldref))
    missing = [a for a, p in members if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"missing LD reference files: {missing}")

    total_in = sum(os.path.getsize(p) for _, p in members)
    print(f"packing {len(members)} files, {total_in / 1e9:.2f} GB -> {out}")

    part = out + ".part"
    try:
        with zipfile.ZipFile(part, "w", compression=zipfile.ZIP_STORED,
                             allowZip64=True) as z:
            for arc, path in members:
                zi = zipfile.ZipInfo(arc, date_time=EPOCH)
                zi.compress_type = zipfile.ZIP_STORED
                zi.external_attr = 0o644 << 16          # fixed perms
                with open(path, "rb") as f, z.open(zi, "w") as dst:
                    while True:
                        buf = f.read(CHUNK)
                        if not buf:
                            break
                        dst.write(buf)
                print(f"  + {arc:22} {os.path.getsize(path) / 1e6:7.1f} MB")
        os.replace(part, out)
    finally:
        if os.path.exists(part):
            os.remove(part)

    h = hashlib.sha256()
    with open(out, "rb") as f:
        for buf in iter(lambda: f.read(CHUNK), b""):
            h.update(buf)
    print(f"\nwrote {out}: {os.path.getsize(out) / 1e9:.2f} GB")
    print(f"sha256: {h.hexdigest()}")


if __name__ == "__main__":
    main()
