import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
pd.set_option("mode.string_storage", "pyarrow")

from . import config
from . import block_ld
from .block_ld import BlockLD

ldref_path = config.ldref_dir()


def get_ldref_snp_df(columns=['ldref_id', 'rsid', 'chr', 'pos_hg19', 'pos_hg38',
                              'ref', 'alt', 'af']):
    return pd.read_parquet(f"{ldref_path}/snps.parquet", columns=columns)


# ============================================================================
# Windowed block-diagonal LD (bpred_ldref format: blocks/chr{c}.npz holds
# the chromosome's symmetric per-row bands -- starts/widths/array -- plus the
# block_sizes that partition the chromosome's SNPs into LD blocks)
# ============================================================================

def get_block_ld(snp_df):
    """Load windowed block-diagonal LD for the given SNPs as a BlockLD.

    Restricts each LD block to the SNPs present in snp_df. snp_df must be sorted
    by ascending ldref_id (as produced by GWAS harmonization); the returned LD's
    row order matches snp_df.
    """
    ldref_ids = snp_df['ldref_id'].to_numpy(dtype=np.int64)
    assert np.all(np.diff(ldref_ids) > 0), "snp_df must be sorted by ascending ldref_id"
    chrs = snp_df['chr'].to_numpy()

    panel = get_ldref_snp_df(columns=['ldref_id', 'chr'])
    chr_lo = panel.groupby('chr')['ldref_id'].min()

    # Pass 1: read only the (small, int) per-chromosome metadata -- never the
    # float bands -- to build the row/block metadata and learn each chromosome's
    # kept band length, so the destination band array can be allocated once.
    chroms = pd.unique(chrs)
    withins, starts_g, widths_g, sizes_g, totals = [], [], [], [], []
    g_off = 0  # running count of kept SNPs (global start of the current chr)
    for chrom in chroms:
        within = ldref_ids[chrs == chrom] - int(chr_lo[chrom])  # chr-local, sorted
        npz = np.load(f"{ldref_path}/blocks/chr{chrom}.npz")
        starts_c, widths_c, block_sizes_c = block_ld.load_block_meta(npz)
        ns, nw, total = block_ld.measure_windowed(starts_c, widths_c, within)
        withins.append(within)
        starts_g.append(ns + g_off)        # re-base to global SNP index
        widths_g.append(nw)
        totals.append(total)
        # block sizes for the kept subset (blocks with no kept SNP disappear)
        ends = np.cumsum(block_sizes_c)
        blk = np.searchsorted(ends, within, side='right')
        cnt = np.bincount(blk, minlength=len(ends))
        sizes_g.append(cnt[cnt > 0])
        g_off += len(within)

    window_starts = np.concatenate(starts_g)
    window_widths = np.concatenate(widths_g)
    sizes = np.concatenate(sizes_g).astype(np.int64)
    row_idxs = block_ld.get_row_idxs(window_widths)

    # Pass 2: allocate the band array once and fill it one chromosome at a time,
    # so peak memory is the final array plus a single chromosome's bands -- not
    # the 2x copy that concatenating per-chromosome subsets would briefly need.
    array = np.empty(int(sum(totals)), dtype=np.float32)
    off = 0
    for chrom, within in zip(chroms, withins):
        npz = np.load(f"{ldref_path}/blocks/chr{chrom}.npz")
        starts_c, widths_c, array_c, _ = block_ld.load_block_full(npz)
        off = block_ld.fill_windowed(array_c, starts_c, widths_c,
                                     within, array, off)
    assert off == len(array), f"filled {off} of {len(array)} band entries"
    return BlockLD(array, window_starts, window_widths, row_idxs, sizes)


def load_chol_factors(snp_df, shrink_corr):
    """Yield (global_start, B) per block from precomputed noise factors, or None.

    Returns None (caller falls back to on-the-fly factoring) unless precomputed
    factors exist for this shrink_corr AND snp_df is the full panel in order
    (the factors are full-block Cholesky/PSD factors, not subsettable).
    """
    cdir = f"{ldref_path}/cholesky"
    manifest = f"{cdir}/manifest.json"
    if not os.path.exists(manifest):
        return None
    with open(manifest) as f:
        if json.load(f).get("shrink_corr") != shrink_corr:
            return None
    ldref_ids = snp_df['ldref_id'].to_numpy()
    n_panel = len(get_ldref_snp_df(columns=['ldref_id']))
    if len(ldref_ids) != n_panel or ldref_ids[0] != 0 or ldref_ids[-1] != n_panel - 1:
        return None   # not the full panel in order

    def gen():
        start = 0
        for chrom in get_ldref_snp_df(columns=['chr'])['chr'].unique():
            d = np.load(f"{cdir}/chr{chrom}.npz")
            for i in range(len(d.files)):
                a = d[f'arr_{i}']
                # each factor is a packed (row-major) lower triangle, length
                # m(m+1)/2 (see precompute_cholesky); fail loudly on a factor
                # whose length isn't triangular rather than mis-shaping it.
                m = int(round((np.sqrt(8 * len(a) + 1) - 1) / 2))
                if m * (m + 1) // 2 != len(a):
                    raise ValueError(
                        f"{cdir}/chr{chrom}.npz factor {i} is not packed "
                        "lower-triangular; regenerate with "
                        "`python -m bpred.utils.precompute_cholesky`")
                B = np.zeros((m, m), dtype=a.dtype)
                B[np.tril_indices(m)] = a
                yield start, B
                start += m
    return gen()
