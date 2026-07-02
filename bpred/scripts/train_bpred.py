"""
Bpred Single-Trait Training

Train single-trait bpred on real GWAS data and compute expected
prediction accuracy (R²) using held-out validation GWAS.
"""

import numpy as np
import pandas as pd
import threadpoolctl
pd.set_option("display.max_rows", 200)

import os

from ..core import bpred
from ..gwas import iq_savage_jansen_2018

# Limit BLAS to single thread to avoid parallelism conflicts
threadpoolctl.threadpool_limits(limits=1, user_api='blas')


def scoring_file(gwas_df, weights):
    """Assemble a PGS-Catalog-style scoring file from a harmonized GWAS frame.

    The effect weight is reported against the panel's alt allele, which is the
    orientation GWAS harmonization aligns beta to (see core.gwas.harmonize_to_panel).
    Positions are hg19/GRCh37.
    """
    return pd.DataFrame({
        'rsID': gwas_df['rsid'].values,
        'chr_name': gwas_df['chr'].values,
        'chr_position': gwas_df['pos_hg19'].values,
        'effect_allele': gwas_df['alt'].values,
        'other_allele': gwas_df['ref'].values,
        'effect_weight': weights,
    })


def get_validation_R2(bpred_results, validation_gwas_df):
    """
    Compute validation R² from pre-computed training results.

    Uses pgs_var from training as the denominator and computes the numerator
    from the validation betas and diagonal SNP variances, so no LD matrices
    need to be loaded.

    Parameters:
    -----------
    bpred_results : dict
        Results dictionary from bpred.bpred(), must contain:
        - gwas_df: training GWAS dataframe
        - weights: posterior mean effect sizes
        - pgs_var: pre-computed PGS variance
    validation_gwas_df : pd.DataFrame
        Validation GWAS summary statistics with columns:
        ldref_id, beta, (other columns optional)

    Returns:
    --------
    R2 : float
        Expected prediction accuracy (R²) on validation cohort

    Formula:
    - sqrt_numerator = sum_i weights_i * Var(X_i) * beta_val_i
    - denominator = pgs_var (pre-computed during training)
    - R2 = sqrt_numerator^2 / denominator

    Where:
    - Var(X_i) = 2 * af_i * (1 - af_i): diagonal SNP variance
    - weights: PGS weights (weights from training)
    - beta_val: validation effect sizes
    """
    print("Computing validation R²")

    # Extract training results
    gwas_df = bpred_results['gwas_df']
    weights = bpred_results['weights']
    pgs_var = bpred_results['pgs_var']  # Pre-computed during training!

    # Add PGS weights
    gwas_df['weight'] = weights

    # Merge validation data (only need beta and af)
    validation_df = pd.merge(
        gwas_df[['ldref_id', 'af', 'weight']],
        validation_gwas_df[['ldref_id', 'beta']],
        on='ldref_id',
        how='inner'
    )

    print(f"  Validating on {len(validation_df)} overlapping SNPs")

    # Compute numerator (only needs diagonal SNP variances - no LD!)
    weights = validation_df['weight'].to_numpy(dtype='float32')
    af = validation_df['af'].to_numpy(dtype='float32')
    beta_val = validation_df['beta'].to_numpy(dtype='float32')
    snp_var = 2 * af * (1 - af)  # Diagonal of sigma matrix

    sqrt_numerator = np.sum(weights * snp_var * beta_val)

    # Compute R² using pre-computed denominator
    R2 = sqrt_numerator**2 / pgs_var if pgs_var > 0 else 0.0

    print(f"\nValidation complete:")
    print(f"  sqrt_numerator = {sqrt_numerator:.6f}")
    print(f"  pgs_var (from training) = {pgs_var:.6f}")
    print(f"  validation R² = {R2:.6f}")

    return R2


def train_bpred(training_gwas=iq_savage_jansen_2018,
                validation_gwas=None,
                output_path="PGSes/iq_bpred.csv",
                config=None):
    print("="*80)
    print(f"Bpred Single-Trait Training ({training_gwas.NAME})")
    print("="*80)

    training_gwas_df = training_gwas.load()

    if validation_gwas:
        validation_gwas_df = validation_gwas.load()
        training_gwas_df = training_gwas_df[training_gwas_df['ldref_id'].isin(validation_gwas_df['ldref_id'])]

    if config is None:
        config = bpred.BpredConfig(
            burn_in=400, num_iter=100, num_chains=4, shrink_corr=0.95
        )
    bpred_results = bpred.bpred(training_gwas_df, config=config)

    if validation_gwas:
        R2 = get_validation_R2(bpred_results, validation_gwas_df)
        print(f"\n  Validation R² = {R2:.4f}")

    # Save normalized PGS weights (unit variance) as a PGS-Catalog-style scoring file
    weights = bpred_results['weights'] / np.sqrt(bpred_results['pgs_var'])
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    scoring_file(bpred_results['gwas_df'], weights).to_csv(output_path, index=False)
    print(f"\nPGS weights saved to {output_path}")

    return bpred_results


if __name__ == "__main__":
    train_bpred()
