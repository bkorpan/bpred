"""
Bpred Directed Two-Trait Training

Train bpred_directed on real GWAS data (IQ -> EA) and compute expected
prediction accuracy (R²) using held-out validation GWAS.
"""

import numpy as np
import pandas as pd
import threadpoolctl
pd.set_option("display.max_rows", 200)

import os

from ..core import bpred_directed
from ..gwas import iq_savage_jansen_2018, ea_okbay_2022
from .train_bpred import get_validation_R2, scoring_file

# Limit BLAS to single thread to avoid parallelism conflicts
threadpoolctl.threadpool_limits(limits=1, user_api='blas')


def extract_trait_from_directed_results(results, gwas_df, trait_idx):
    """
    Extract single trait from directed results in single-trait format

    Parameters:
    -----------
    results : dict
        Two-trait bpred results from bpred_directed.bpred_directed()
    gwas_df : pd.DataFrame
        Original merged GWAS DataFrame
    trait_idx : int
        Which trait to extract (0 or 1)

    Returns:
    --------
    dict : Single-trait formatted results compatible with get_validation_R2()
    """
    suffix = f'_{trait_idx + 1}'  # _1 or _2

    trait_gwas_df = gwas_df.copy()
    trait_gwas_df['beta'] = gwas_df[f'beta{suffix}']
    trait_gwas_df['se'] = gwas_df[f'se{suffix}']

    weights = results[f'weights_{trait_idx + 1}']
    pgs_var = results[f'pgs_{trait_idx + 1}_var']

    return {
        'gwas_df': trait_gwas_df,
        'weights': weights,
        'pgs_var': pgs_var,
    }


def train_directed(trait_1_gwas=iq_savage_jansen_2018,
                   trait_2_gwas=ea_okbay_2022,
                   validation_gwas=None,
                   output_prefix="PGSes",
                   config=None):
    print("\n" + "="*80)
    print(f"Directed Two-Trait Training ({trait_1_gwas.NAME} -> {trait_2_gwas.NAME})")
    print("="*80)

    # Load training GWAS for both traits
    print(f"\nLoading training GWAS:")
    training_dfs = []
    for mod in [trait_1_gwas, trait_2_gwas]:
        print(f"  {mod.NAME}")
        training_dfs.append(mod.load())

    # Find common SNPs
    common_snps = set(training_dfs[0]['ldref_id']) & set(training_dfs[1]['ldref_id'])
    if validation_gwas:
        validation_df = validation_gwas.load()
        common_snps &= set(validation_df['ldref_id'])
    print(f"  Common SNPs: {len(common_snps)}")

    for i in range(len(training_dfs)):
        training_dfs[i] = training_dfs[i][training_dfs[i]['ldref_id'].isin(common_snps)].reset_index(drop=True)

    # Merge into single DataFrame
    merged_df = training_dfs[0][['ldref_id', 'rsid', 'chr', 'pos_hg19',
                                 'ref', 'alt', 'af']].copy()
    merged_df['beta_1'] = training_dfs[0]['beta'].values
    merged_df['se_1'] = training_dfs[0]['se'].values
    merged_df['N_eff_1'] = training_dfs[0]['N_eff'].values

    trait2_indexed = training_dfs[1].set_index('ldref_id')
    merged_df['beta_2'] = trait2_indexed.loc[merged_df['ldref_id'], 'beta'].values
    merged_df['se_2'] = trait2_indexed.loc[merged_df['ldref_id'], 'se'].values
    merged_df['N_eff_2'] = trait2_indexed.loc[merged_df['ldref_id'], 'N_eff'].values
    print(f"  Merged DataFrame: {len(merged_df)} SNPs")

    if config is None:
        config = bpred_directed.BpredDirectedConfig(
            burn_in=400, num_iter=100, num_chains=4, shrink_corr=0.95
        )

    bpred_results = bpred_directed.bpred_directed(merged_df, config=config)

    if validation_gwas:
        filtered_gwas_df = bpred_results['gwas_df']
        iq_results = extract_trait_from_directed_results(bpred_results, filtered_gwas_df, trait_idx=0)
        R2 = get_validation_R2(iq_results, validation_df)
        print(f"\n  Validation R² = {R2:.4f}")

    # Save normalized PGS weights (unit variance)
    os.makedirs(output_prefix, exist_ok=True)
    gwas_df = bpred_results['gwas_df']
    for i, mod in [(1, trait_1_gwas), (2, trait_2_gwas)]:
        w = bpred_results[f'weights_{i}'] / np.sqrt(bpred_results[f'pgs_{i}_var'])
        path = f"{output_prefix}/{mod.TRAIT.lower()}_directed.csv"
        scoring_file(gwas_df, w).to_csv(path, index=False)
        print(f"PGS weights saved to {path}")

    return bpred_results


if __name__ == "__main__":
    train_directed()
