"""Build bpred_ldref from the raw LD exported by build_bpred_ldref.R.

The R step reads the LDpred2 hm3_plus .rds reference (S4 sparse matrices Python
can't read) and writes, per chromosome, the LD in CSC form plus per-variant
metadata. This step does the heavy compute in numba: within each native LD block
it greedily prunes variants with R^2 > 0.99 (higher-MAF kept first), bands the
kept block (each row trimmed to its first..last nonzero column), and writes the
runtime layout:

  snps.parquet          ldref_id, rsid, chr, pos_hg19, pos_hg38, ref, alt, af
                        (genome order; pos_hg19 = GRCh37, pos_hg38 = GRCh38,
                         the latter nullable where no hg38 mapping exists)
  blocks/chr{c}.npz     windowed LD for the chromosome (lower-triangular):
                          starts       per-row band start col (0-based, in chr)
                          widths       per-row LOWER band width (cols [start, i])
                          array        concatenated lower per-row bands
                          block_sizes  LD block sizes (partition the chr's rows)
                        The full symmetric band is rebuilt on load by
                        block_ld.load_block_full (halves the stored size).

Transient R handoff per chromosome (consumed and deleted here):
  chr{c}.ld_x.bin  float64 CSC values
  chr{c}.ld_i.bin  int32   CSC row indices (0-based)
  chr{c}.ld_p.bin  int32   CSC column pointers (length n+1)
  chr{c}.maf.bin   float64 minor-allele freq, chr order (the pruning key)
  chr{c}.meta.tsv  block_id, chr, pos, pos_hg38, a0, a1, rsid, af_UKBB  (chr order, no header)
"""
import sys, os
import numpy as np
import numba
import pandas as pd
from scipy.sparse import csc_matrix

from bpred.core import config
from bpred.core.block_ld import (BlockLD, get_row_idxs, _band_from_dense,
                                 to_lower as _to_lower)

# OUT is the built panel (config.ldref_dir()); must match OUT in
# build_bpred_ldref.R, which derives it from the same config.json.
OUT = config.ldref_dir()
B = f"{OUT}/blocks"
THR = float(np.sqrt(0.99))


@numba.njit(cache=True)
def _prune_block(Rb, order_idx, thr):
    """Greedy MAF-ordered LD prune, matching the reference R implementation.

    order_idx lists the block's variants by descending MAF (R order() order).
    Keep v unless it is already an LD-neighbor (|r|>thr) of a kept higher-MAF
    variant; keeping v then excludes all of v's neighbors. Returns the kept
    indices in ascending order (== R's which(kept)).
    """
    m = Rb.shape[0]
    excluded = np.zeros(m, np.bool_)
    kept = np.zeros(m, np.bool_)
    for t in range(m):
        v = order_idx[t]
        if excluded[v]:
            continue
        kept[v] = True
        for u in range(m):
            if abs(Rb[u, v]) > thr:
                excluded[u] = True
    return np.where(kept)[0]


def _block_bounds(block_id):
    """Half-open [start, end) of each maximal run of equal block_id.

    Matches R's rle(block_id): a block is a maximal run of consecutive equal ids.
    """
    change = np.flatnonzero(np.diff(block_id)) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(block_id)]))
    return starts, ends


def build_chr(cc, sample=3):
    x = np.fromfile(f"{B}/chr{cc}.ld_x.bin", dtype="<f8")
    i = np.fromfile(f"{B}/chr{cc}.ld_i.bin", dtype="<i4")
    p = np.fromfile(f"{B}/chr{cc}.ld_p.bin", dtype="<i4")
    n = len(p) - 1
    M = csc_matrix((x, i.astype(np.int64), p.astype(np.int64)), shape=(n, n))

    meta = pd.read_csv(f"{B}/chr{cc}.meta.tsv", sep="\t", header=None,
                       names=["block_id", "chr", "pos_hg19", "pos_hg38",
                              "ref", "alt", "rsid", "af"],
                       dtype={"block_id": "int64", "chr": "int", "pos_hg19": "int",
                              "pos_hg38": "Int64",  # nullable: NA where no hg38 map
                              "ref": "string", "alt": "string", "rsid": "string",
                              "af": "float64"})
    assert len(meta) == n, f"chr{cc}: meta {len(meta)} != matrix dim {n}"
    block_id = meta["block_id"].to_numpy()
    maf = np.fromfile(f"{B}/chr{cc}.maf.bin", dtype="<f8")  # exact pruning key from R
    assert len(maf) == n, f"chr{cc}: maf {len(maf)} != matrix dim {n}"

    # Prune + band each block; assemble the chromosome's windowed arrays.
    bstarts, bends = _block_bounds(block_id)
    arrays, starts_l, widths_l, sizes_l, kept_idx = [], [], [], [], []
    chr_pos = 0
    for lo, hi in zip(bstarts, bends):
        Rb = np.asarray(M[lo:hi, lo:hi].toarray(), dtype=np.float64)  # symmetric dense
        order_idx = np.argsort(-maf[lo:hi], kind="stable")            # == R order(decreasing=TRUE)
        keep = _prune_block(Rb, order_idx, THR)
        m = len(keep)
        Rk = np.ascontiguousarray(Rb[np.ix_(keep, keep)], dtype=np.float32)
        band, ws, ww, _ = _band_from_dense(Rk.reshape(-1),
                                           np.array([m], dtype=np.int64))
        arrays.append(band)
        starts_l.append(ws + chr_pos)         # re-base to 0-based within chromosome
        widths_l.append(ww)
        sizes_l.append(m)
        kept_idx.append(lo + keep)
        chr_pos += m

    array = np.concatenate(arrays).astype(np.float32)
    starts = np.concatenate(starts_l).astype(np.int32)
    widths = np.concatenate(widths_l).astype(np.int32)
    sizes = np.asarray(sizes_l, dtype=np.int32)
    kept_idx = np.concatenate(kept_idx)

    # validate the largest few blocks: exact diagonal, symmetric, no residual R2>0.99
    w = BlockLD(array, starts.astype(np.int64), widths.astype(np.int64),
                get_row_idxs(widths.astype(np.int64)), sizes.astype(np.int64))
    wd = ws_err = wr = 0.0
    for b in np.argsort(sizes)[::-1][:sample]:
        R = w.reconstruct_block(int(b))
        wd = max(wd, float(np.abs(np.diag(R) - 1).max()))
        ws_err = max(ws_err, float(np.abs(R - R.T).max()))
        wr = max(wr, float(np.abs(R - np.eye(R.shape[0], dtype=np.float32)).max()))

    # Store only the lower band per row (columns [start_i, i]); the full
    # symmetric band is rebuilt on load (block_ld.load_block_full). This halves
    # the on-disk/download size.
    lower_widths, lower_array = _to_lower(starts.astype(np.int64),
                                          widths.astype(np.int64), array)
    np.savez(f"{B}/chr{cc}.npz", starts=starts,
             widths=lower_widths.astype(np.int32), array=lower_array,
             block_sizes=sizes)

    k = meta.iloc[kept_idx][["chr", "pos_hg19", "pos_hg38", "ref", "alt", "rsid", "af"]]
    k = k.reset_index(drop=True)
    k["af"] = k["af"].astype("float32")
    assert len(k) == int(sizes.sum()), f"chr{cc}: kept {len(k)} != {sizes.sum()}"

    for ext in ("ld_x.bin", "ld_i.bin", "ld_p.bin", "maf.bin", "meta.tsv"):
        os.remove(f"{B}/chr{cc}.{ext}")

    print(f"chr{cc}: kept={sizes.sum():,} blocks={len(sizes)} maxblk={sizes.max()} "
          f"band={array.nbytes / 1e9:.2f}GB | diag_err={wd:.1e} sym_err={ws_err:.1e} "
          f"max|r|={wr:.5f} R2<=0.99:{wr <= THR + 1e-6}")
    return k


def main(chroms):
    # Every requested chromosome MUST have its R handoff. A missing transient
    # means the R export silently dropped that chromosome (e.g. an OOM-killed
    # worker); skipping it here would finalize a chromosome-short panel with no
    # error -- exactly the failure mode that quietly produced a chr2-less panel.
    missing = [cc for cc in chroms if not os.path.exists(f"{B}/chr{cc}.ld_p.bin")]
    if missing:
        raise SystemExit(
            f"missing R export for chr: {', '.join(missing)} -- rerun "
            "build_bpred_ldref.R (it should now fail loudly on a dropped "
            "chromosome)")

    parts = [build_chr(cc) for cc in chroms]
    snps = pd.concat(parts, ignore_index=True)
    snps.insert(0, "ldref_id", np.arange(len(snps)))
    snps["chr"] = snps["chr"].astype("string")
    snps = snps[["ldref_id", "rsid", "chr", "pos_hg19", "pos_hg38", "ref", "alt", "af"]]
    # match the existing panel's nullable extension dtypes exactly
    snps = snps.astype({"ldref_id": "Int64", "pos_hg19": "Int64",
                        "pos_hg38": "Int64", "af": "Float32"})

    # Genome-order invariant the runtime relies on: ldref.get_block_ld maps a
    # SNP to its LD-block row via ldref_id - (its chromosome's min ldref_id),
    # and load_chol_factors keys the full-panel check on ldref_id 0..n-1. That
    # only holds if ldref_id is contiguous, each chromosome is a single ascending
    # run, and positions are non-decreasing within it -- assert it here rather
    # than let a mis-ordered build desync the parquet from the blocks silently.
    ids = snps["ldref_id"].to_numpy(dtype="int64")
    assert np.array_equal(ids, np.arange(len(snps))), "ldref_id is not 0..n-1"
    chrom = snps["chr"].to_numpy()
    bounds = np.flatnonzero(chrom[1:] != chrom[:-1]) + 1
    runs = np.split(chrom, bounds)
    assert len({r[0] for r in runs}) == len(runs), \
        "chromosome rows are not contiguous (a chr appears in two runs)"
    pos = snps["pos_hg19"].to_numpy(dtype="int64")
    for lo, hi in zip(np.r_[0, bounds], np.r_[bounds, len(snps)]):
        assert np.all(np.diff(pos[lo:hi]) >= 0), \
            f"positions not non-decreasing within chr {chrom[lo]}"

    # Only write the genome-wide snps.parquet when the full panel was built;
    # gate on the requested set, not len()==22, so a partial-chromosome run
    # (e.g. a re-run of a subset) can't overwrite it with a short index.
    if set(chroms) == {str(c) for c in range(1, 23)}:
        snps.to_parquet(f"{OUT}/snps.parquet")
        print(f"\nWrote snps.parquet: {len(snps):,} variants")

    npz_gb = sum(os.path.getsize(f"{B}/chr{c}.npz") for c in chroms
                 if os.path.exists(f"{B}/chr{c}.npz")) / 1e9
    print(f"blocks: {npz_gb:.1f} GB across {len(chroms)} npz files")


if __name__ == "__main__":
    chroms = sys.argv[1:] if len(sys.argv) > 1 else [str(c) for c in range(1, 23)]
    main(chroms)
