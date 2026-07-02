#!/usr/bin/env python3
"""Precompute per-block GWAS-noise factors for the bpred_ldref panel.

For each LD block we need a factor B with B B' = R_b so that simulated noise is
S^-1 B z (z ~ N(0,I)). Doing this per simulation is expensive: ~44% of the panel's
blocks are not positive-definite (the 3 cM truncation; HLA strongly so, lambda_min
~ -0.2), so they need an eigendecomposition, which costs ~20 min genome-wide. This
script does it once and stores the factors; sample_gwas_noise then just loads them.

Per block (after shrinking the correlation by shrink_corr) we take a
lower-triangular Cholesky factor L (L L' = M):
  - PD block:        M = R_b,                            L = Cholesky(R_b)
  - indefinite block: M = V diag(max(w, floor)) V',      L = Cholesky(M)  (eigh)
Because L's strict upper triangle is zero, only its row-major lower triangle is
stored (float32, length m(m+1)/2) in {ld_dir}/bpred_ldref/cholesky/chr{c}.npz,
halving the factor on disk; ldref.load_chol_factors unpacks it back to
a dense lower-triangular factor. cholesky/manifest.json records shrink_corr.
Run after building the panel:
    python -m bpred.utils.precompute_cholesky [--shrink-corr 0.99]
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import threadpoolctl

from ..core import ldref
from ..core.block_ld import BlockLD, get_row_idxs, load_block_full


def factor_block(R, shrink_corr, floor=1e-6):
    """Return (packed_L, was_projected): the block's noise factor as a packed
    lower triangle.

    We need B with B B' = M, where M is the shrunk block if PD, else its
    nearest-PSD surrogate V diag(max(w, floor)) V' (PD since floor > 0). We return
    a *lower-triangular* factor L of M (L L' = M), so the simulated noise L z is
    distributionally identical to the dense eigen-factor's but only L's row-major
    lower triangle need be stored -- halving the factor on disk.

    On the indefinite path, instead of forming the dense M and Cholesky-factoring
    it, we take an LQ of the eigen-factor A = V diag(sqrt(max(w, floor))): with
    A' = Q R (R upper-triangular), A A' = R' R, so L = R' is lower-triangular with
    L L' = A A' = M. This avoids materializing the dense m x m M (lower peak
    memory -> more parallel workers) and is fewer flops than gemm + Cholesky.
    `packed_L` is L[tril_indices] (length m(m+1)/2); ldref.load_chol_factors
    unpacks it.
    """
    R = R.astype(np.float64)
    if shrink_corr < 1.0:
        R = R * shrink_corr
        np.fill_diagonal(R, 1.0)
    try:
        L, proj = np.linalg.cholesky(R), False
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(R)
        A = V * np.sqrt(np.maximum(w, floor))       # dense factor, A A' = M
        R_ = np.linalg.qr(A.T, mode='r')            # A' = Q R_, so A A' = R_' R_
        L, proj = R_.T, True                        # lower-triangular, L L' = M
    m = L.shape[0]
    return L[np.tril_indices(m)].astype(np.float32), proj


def factor_chr(chrom, shrink_corr, out):
    """Factor and save every block of one chromosome (blocks done serially here;
    the parallelism is across chromosomes -- see main). Returns (chrom, n_blocks,
    n_projected)."""
    d = np.load(f"{ldref.ldref_path}/blocks/chr{chrom}.npz")
    starts, widths, array, block_sizes = load_block_full(d)
    w = BlockLD(array, starts, widths,
                get_row_idxs(widths), block_sizes)
    factors, n_proj = [], 0
    for b in range(w.n_blocks):
        packed, was_proj = factor_block(w.reconstruct_block(b), shrink_corr)
        factors.append(packed)            # packed lower triangle, m(m+1)/2
        n_proj += was_proj
    np.savez(f"{out}/chr{chrom}.npz", *factors)
    return chrom, len(factors), n_proj


def _avail_gb(default=8.0):
    """Available RAM in GB from /proc/meminfo (Linux), or a conservative default."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1e6   # kB -> GB
    except OSError:
        pass
    return default


def _peak_gb(m):
    """Rough peak working set (GB) to factor an m x m block: the float32 dense
    block, the float64 copy, and -- on the indefinite path -- the eigenvectors
    plus one more m x m for the eigen-factor / QR."""
    return m * m * (4 + 8 + 8 + 8) / 1e9


def main(shrink_corr=0.99, workers=None):
    out = os.path.join(ldref.ldref_path, "cholesky")
    os.makedirs(out, exist_ok=True)
    chroms = list(ldref.get_ldref_snp_df(columns=['chr'])['chr'].unique())
    maxblk = {c: int(np.load(f"{ldref.ldref_path}/blocks/chr{c}.npz")['block_sizes'].max())
              for c in chroms}
    chroms.sort(key=lambda c: -maxblk[c])   # biggest first: better load balance

    # Parallelize across chromosomes, one worker each. (Block-level scheduling was
    # tried and bought only ~3%: the cost is the volume of large eigendecomp-
    # ositions for the nearest-PSD projection, which are memory-bandwidth bound
    # and run only ~10 wide -- so neither finer scheduling, more workers, nor
    # multithreaded BLAS shortens it.) Each worker transiently needs several GB
    # for its largest block, so cap the worker count by RAM; override --workers.
    per_worker = _peak_gb(maxblk[chroms[0]])
    by_mem = max(1, int(0.85 * _avail_gb() / per_worker))
    n_workers = workers or max(1, min(os.cpu_count() or 1, len(chroms), by_mem))
    print(f"Factoring {len(chroms)} chromosomes on {n_workers} workers "
          f"(~{per_worker:.1f}GB/worker peak)", flush=True)

    t0 = time.time()
    n_blocks = n_proj = 0
    with threadpoolctl.threadpool_limits(limits=1, user_api='blas'):
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(factor_chr, c, shrink_corr, out) for c in chroms]
            for fut in as_completed(futs):
                chrom, nb, proj = fut.result()
                n_blocks += nb
                n_proj += proj
                print(f"  chr{chrom}: {nb} blocks, {proj} nearest-PSD "
                      f"[{time.time()-t0:.0f}s]", flush=True)

    json.dump({"shrink_corr": shrink_corr}, open(f"{out}/manifest.json", "w"))
    print(f"Done: {n_blocks} blocks ({n_proj} nearest-PSD) in {time.time()-t0:.0f}s; "
          f"factors in {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shrink-corr", type=float, default=0.99)
    ap.add_argument("--workers", type=int, default=None,
                    help="parallel chromosomes (default min(cpu, n_chr); "
                         "lower to cap memory)")
    args = ap.parse_args()
    main(args.shrink_corr, args.workers)
