#!/usr/bin/env python3
"""Download the published LDpred2 HapMap3+ ("hm3_plus") LD reference.

This is the *build input* consumed by build_bpred_ldref.{R,py}, not a runtime
panel. It fetches, into a destination directory:
  - map.rds                  the variant map (map_hm3_plus.rds, from figshare)
  - LD_with_blocks_chr*.rds  the per-chromosome LD matrices (a ~14 GB zip hosted
                             on Google Drive, per the figshare description)

Source: https://figshare.com/articles/dataset/LD_reference_for_HapMap3_/21305061

Then build the pruned panel:
  Rscript bpred/utils/build_bpred_ldref.R
  python -m bpred.utils.build_bpred_ldref
"""
import argparse
import glob
import os
import urllib.request
import zipfile

import gdown

from bpred.core import config

# map_hm3_plus.rds (figshare article 21305061)
MAP_URL = "https://ndownloader.figshare.com/files/37802721"
# per-chromosome LD matrices zip, on Google Drive (per the figshare description)
LD_GDRIVE_ID = "17dyKGA2PZjMsivlYb_AjDmuZjM1RIGvs"

N_CHROMS = 22


def _ld_present(dest):
    """True if all 22 per-chromosome LD matrices are already extracted."""
    return all(os.path.exists(os.path.join(dest, f"LD_with_blocks_chr{c}.rds"))
               for c in range(1, N_CHROMS + 1))


def _download_atomic(url, dest_path):
    """Download to a .part sibling, then atomically rename into place.

    Writing straight to dest_path leaves a truncated file at the real name if
    the transfer is interrupted -- which later existence checks then mistake for
    a complete download. The temp-then-rename keeps dest_path either absent or
    whole.
    """
    part = dest_path + ".part"
    try:
        urllib.request.urlretrieve(url, part)
        os.replace(part, dest_path)
    finally:
        if os.path.exists(part):
            os.remove(part)


def main():
    # default destination is config.ldpred2_dir(), the same directory
    # build_bpred_ldref.R reads as its source.
    default_dest = config.ldpred2_dir()
    ap = argparse.ArgumentParser(
        description="Download the hm3_plus LD reference (build input).")
    ap.add_argument("--dest", default=default_dest,
                    help=f"destination directory (default: {default_dest})")
    ap.add_argument("--force", action="store_true",
                    help="re-download even if files are already present")
    args = ap.parse_args()
    os.makedirs(args.dest, exist_ok=True)

    map_path = os.path.join(args.dest, "map.rds")
    if args.force or not os.path.exists(map_path):
        print(f"Downloading map -> {map_path}")
        _download_atomic(MAP_URL, map_path)
    else:
        print(f"map.rds already present, skipping ({map_path})")

    # Skip the expensive ~14 GB fetch when the extracted matrices already exist;
    # the build step is separate and may be re-run without re-downloading.
    if not args.force and _ld_present(args.dest):
        print(f"All {N_CHROMS} LD matrices already present, skipping download")
    else:
        zip_path = os.path.join(args.dest, "ldref_hm3_plus.zip")
        part_path = zip_path + ".part"
        print("Downloading LD matrices from Google Drive (~14 GB)...")
        out = gdown.download(f"https://drive.google.com/uc?id={LD_GDRIVE_ID}",
                             part_path, quiet=False)
        # gdown returns None on failure, and on a quota/interstitial hit it can
        # save an HTML error page that only fails later as a BadZipFile. Validate
        # before committing to the slow extract.
        if out is None or not zipfile.is_zipfile(part_path):
            if os.path.exists(part_path):
                os.remove(part_path)
            raise RuntimeError(
                "Google Drive download did not yield a valid zip. This is "
                "usually a Drive quota/virus-scan limit on the large file. "
                "Retry later, or download it manually from the figshare record "
                "(https://figshare.com/articles/dataset/LD_reference_for_HapMap3_/"
                "21305061) and extract LD_with_blocks_chr*.rds into "
                f"{args.dest}.")
        os.replace(part_path, zip_path)

        print(f"Extracting {zip_path} ...")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(args.dest)

        # flatten in case the archive nests the .rds files in a subdirectory
        if not os.path.exists(os.path.join(args.dest, "LD_with_blocks_chr1.rds")):
            hits = glob.glob(os.path.join(args.dest, "**", "LD_with_blocks_chr1.rds"),
                             recursive=True)
            if hits:
                sub = os.path.dirname(hits[0])
                for f in glob.glob(os.path.join(sub, "*.rds")):
                    os.replace(f, os.path.join(args.dest, os.path.basename(f)))

        # the extracted .rds reference is what LDpred2 and the build consume; the
        # ~14 GB archive itself is no longer needed.
        os.remove(zip_path)

    n = len(glob.glob(os.path.join(args.dest, "LD_with_blocks_chr*.rds")))
    print(f"Done: {n} LD matrices + map.rds in {args.dest}")
    print("Next: Rscript bpred/utils/build_bpred_ldref.R && "
          "python -m bpred.utils.build_bpred_ldref")


if __name__ == "__main__":
    main()
