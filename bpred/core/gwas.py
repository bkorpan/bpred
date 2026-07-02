import os

import numpy as np
import pandas as pd
pd.set_option("mode.string_storage", "pyarrow")

from . import config
from . import ldref

harmonized_dir = os.path.join(config.get_config()['working_dir'], 'harmonized_gwas')

# Canonical fields and their dtypes. A per-GWAS column map (see bpred/gwas/)
# maps these names to the columns of a particular summary-statistics file.
CANONICAL_DTYPES = {
    'rsid': 'string',
    'chr': 'string',
    'pos': 'Int64',
    'effect_allele': 'string',
    'other_allele': 'string',
    'effect_allele_frequency': 'Float32',
    'beta': 'Float32',
    'se': 'Float32',
    'p_value': 'Float32',
    'N_eff': 'Float32',
}


def get_n_vec(af, se):
    n_vec = 1 / (2 * af * (1 - af) * se**2)
    return n_vec


def read_sumstats(path, column_map, separator):
    """Read a raw summary-statistics file and map it to canonical columns.

    column_map maps canonical field -> column name in the file (a subset of
    CANONICAL_DTYPES). Allele columns are upper-cased, and effect/other allele
    are renamed to alt/ref to match the reference panel.
    """
    file_to_canon = {file_col: canon for canon, file_col in column_map.items()}
    dtypes = {file_col: CANONICAL_DTYPES[canon] for file_col, canon in file_to_canon.items()}
    ss_df = pd.read_csv(path, sep=separator, usecols=list(file_to_canon), dtype=dtypes)
    ss_df.rename(columns=file_to_canon, inplace=True)

    ss_df['effect_allele'] = ss_df['effect_allele'].str.upper()
    ss_df['other_allele'] = ss_df['other_allele'].str.upper()
    ss_df.rename(columns={'effect_allele': 'alt', 'other_allele': 'ref'}, inplace=True)
    return ss_df


def harmonize_to_panel(ss_df, build='hg19'):
    """Merge summary statistics onto the reference-panel SNPs.

    Matches each SNP to the panel on position+alleles (or rsid+alleles),
    trying both allele orientations and flipping beta / effect-allele frequency
    for the reverse match. SNPs that match ambiguously are dropped. The result
    is sorted by ascending ldref_id, as the models expect.

    `build` ('hg19' or 'hg38') selects which reference coordinate the GWAS
    positions are matched against -- the panel carries both pos_hg19 and pos_hg38
    -- so a GWAS reported in either build harmonizes without liftover. Panel
    variants with no hg38 mapping (pos_hg38 is NA) simply fail to match an hg38
    GWAS on position; matching by rsid is unaffected. The harmonized frame
    carries both panel coordinates regardless of `build`.

    Strand: this matches on alleles only and does no strand disambiguation,
    which is safe because the built panel contains NO palindromic (A/T, C/G)
    SNPs (verified: 0 of 1,141,514 rows in bpred_ldref/snps.parquet --
    whether excluded by the upstream LDpred2 hm3_plus reference or dropped
    during the prune/build step was not traced). For a non-palindromic SNP the
    alleles fix the orientation unambiguously, so a GWAS on the opposite strand
    simply fails to match and is dropped rather than being kept with a flipped
    sign. If the panel is ever rebuilt to retain palindromes, this needs an
    allele-frequency concordance check added here.
    """
    pos_col = None
    if 'chr' in ss_df.columns and 'pos' in ss_df.columns:
        # Align the GWAS position onto the panel coordinate for its genome build,
        # then match on that column (the panel has both pos_hg19 and pos_hg38).
        try:
            pos_col = {'hg19': 'pos_hg19', 'hg38': 'pos_hg38'}[build]
        except KeyError:
            raise ValueError(f"build must be 'hg19' or 'hg38', got {build!r}")
        ss_df = ss_df.rename(columns={'pos': pos_col})
        keys = ['chr', pos_col, 'ref', 'alt']
        # A missing position is not a valid match key, but pandas merges <NA> to
        # <NA>: without dropping NA keys an unplaced GWAS row could spuriously
        # match a panel variant that also lacks this build's coordinate (827 have
        # no hg38 position) whenever their chr/ref/alt agree. Guard both sides
        # (the GWAS side here, the panel side once it is loaded below).
        ss_df = ss_df.dropna(subset=[pos_col])
    elif 'rsid' in ss_df.columns:
        keys = ['rsid', 'ref', 'alt']
    else:
        assert False, "not enough information"

    ss_df_flipped = ss_df.copy()
    ss_df_flipped.rename(columns={'ref': 'alt', 'alt': 'ref'}, inplace=True)

    if 'beta' in ss_df.columns:
        ss_df_flipped['beta'] = -ss_df_flipped['beta']
    if 'effect_allele_frequency' in ss_df.columns:
        ss_df_flipped['effect_allele_frequency'] = 1 - ss_df_flipped['effect_allele_frequency']

    ldref_snp_df = ldref.get_ldref_snp_df()
    if pos_col is not None:
        ldref_snp_df = ldref_snp_df.dropna(subset=[pos_col])

    ss_df = pd.merge(ldref_snp_df, ss_df, on=keys, how='inner', suffixes=('', '_drop'))
    ss_df.drop(columns=[col for col in ss_df.columns if col.endswith('_drop')], inplace=True)
    ss_df_flipped = pd.merge(ldref_snp_df, ss_df_flipped, on=keys, how='inner', suffixes=('', '_drop'))
    ss_df_flipped.drop(columns=[col for col in ss_df_flipped.columns if col.endswith('_drop')], inplace=True)

    ss_df = pd.concat([ss_df, ss_df_flipped])

    ss_df.drop_duplicates(subset='ldref_id', keep=False, inplace=True)
    ss_df.sort_values(by='ldref_id', inplace=True, ignore_index=True)
    return ss_df


def finalize(ss_df):
    """Derive z_score, af and N_eff once a frame is harmonized to the panel."""
    ss_df['z_score'] = ss_df['beta'] / ss_df['se']

    if 'effect_allele_frequency' in ss_df.columns:
        ss_df['af'] = ss_df['effect_allele_frequency']
        ss_df.drop(columns='effect_allele_frequency', inplace=True)

    if 'N_eff' not in ss_df.columns:
        ss_df['N_eff'] = get_n_vec(ss_df['af'], ss_df['se'])

    return ss_df


def harmonized_gwas(name, path, column_map, separator, build='hg19', invalidate=False):
    """Load a GWAS harmonized to the reference panel, caching to parquet.

    The per-GWAS loaders in bpred/gwas/ call this with their own file path,
    column map, separator and genome build ('hg19' or 'hg38'; see
    harmonize_to_panel). The harmonized frame is cached at
    {working_dir}/harmonized_gwas/{name}.parquet.
    """
    cache_path = os.path.join(harmonized_dir, f"{name}.parquet")
    if os.path.exists(cache_path) and not invalidate:
        print(f"Loading cached {name} GWAS")
        ss_df = pd.read_parquet(cache_path)
        print(f"  {len(ss_df)} SNPs")
        return ss_df

    print(f"Harmonizing {name} GWAS")
    ss_df = read_sumstats(path, column_map, separator)
    ss_df = harmonize_to_panel(ss_df, build=build)
    ss_df = finalize(ss_df)

    # Write to a temp sibling then atomically rename: harmonization is slow and
    # interruptible, and a partial parquet left at cache_path would be trusted by
    # the existence check above on the next call.
    os.makedirs(harmonized_dir, exist_ok=True)
    tmp_path = f"{cache_path}.tmp{os.getpid()}"
    try:
        ss_df.to_parquet(tmp_path)
        os.replace(tmp_path, cache_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    print(f"Saved harmonized {name} GWAS to {cache_path}")
    return ss_df
