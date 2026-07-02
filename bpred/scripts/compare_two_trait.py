"""
Compare both two-trait models (shared, directed) against each other and the
MTAG + single-trait Bpred baseline, under both two-trait DGPs.

Directed DGP (bpred_directed correctly specified):
- Trait 1: β̂₁ = S⁻¹RS·γ₁ + noise₁
- Trait 2: β̂₂ = S⁻¹RS·(λ·γ₁ + γ₂) + noise₂

Shared DGP (bpred_shared correctly specified):
- Trait 1: β̂₁ = S⁻¹RS·(γ_s + γ₁) + noise₁
- Trait 2: β̂₂ = S⁻¹RS·(λ·γ_s + γ₂) + noise₂

All γ vectors are independent spike-and-slab. Each DGP is run through all three
methods so neither two-trait model is only ever evaluated on its own home turf.
MTAG enhances each trait's sumstats jointly, then a single-trait Bpred is fit to
each enhanced trait.
"""

import numpy as np
import pandas as pd
import threadpoolctl
threadpoolctl.threadpool_limits(limits=1, user_api='blas')

from ..core import ldref
from ..core import bpred
from ..core import bpred_shared
from ..core import bpred_directed
from ..external import mtag
from ..simulation.simulate_gwas import (
    sample_effects_with_architecture,
    compute_gwas_signal,
    sample_gwas_noise,
    build_gwas_df,
    compute_S_from_af
)

# Cross-trait and sampling settings shared by both DGPs
LAMBDA_TRUE = 0.64
RHO_TRUE = 0.2
N_SAMPLES_1 = 250_000
N_SAMPLES_2 = 3_000_000
SHRINK_CORR = 0.99

# Gibbs sampler settings shared by all methods
BURN_IN = 400
NUM_ITER = 100
NUM_CHAINS = 4


def get_validation_R2(weights, Sigma_gamma, pgs_var):
    """Expected validation R² = (w' Σγ)² / pgs_var."""
    cov = np.dot(weights, Sigma_gamma)
    return cov**2 / pgs_var if pgs_var > 0 else 0.0


def mtag_bpred_R2(bpred_results, mtag_df, full_ldref_ids, Sigma_gamma):
    """R² for a single-trait Bpred fit on MTAG output.

    MTAG may drop SNPs, so align Sigma_gamma (indexed over the full simulated
    SNP set) to the SNPs MTAG retained before computing R².
    """
    retained = set(mtag_df['ldref_id'])
    mask = np.array([rid in retained for rid in full_ldref_ids])
    return get_validation_R2(bpred_results['weights'], Sigma_gamma[mask],
                             bpred_results['pgs_var'])


def assemble_dgp(snp_df, signal_1, signal_2, Sigma_gamma_1, Sigma_gamma_2):
    """Add correlated noise, build per-trait GWAS frames, and merge to two-trait format."""
    raw_noise_1 = sample_gwas_noise(snp_df)
    raw_noise_2_indep = sample_gwas_noise(snp_df)
    raw_noise_2 = RHO_TRUE * raw_noise_1 + np.sqrt(1 - RHO_TRUE**2) * raw_noise_2_indep

    gwas_df_1 = build_gwas_df(snp_df, signal_1, raw_noise_1, N_SAMPLES_1)
    gwas_df_2 = build_gwas_df(snp_df, signal_2, raw_noise_2, N_SAMPLES_2)

    merged_df = snp_df[['ldref_id', 'chr', 'pos_hg19', 'af']].copy()
    merged_df['beta_1'] = gwas_df_1['beta'].values
    merged_df['se_1'] = gwas_df_1['se'].values
    merged_df['N_eff_1'] = gwas_df_1['N_eff'].values
    merged_df['beta_2'] = gwas_df_2['beta'].values
    merged_df['se_2'] = gwas_df_2['se'].values
    merged_df['N_eff_2'] = gwas_df_2['N_eff'].values

    return {
        'merged_df': merged_df,
        'gwas_df_1': gwas_df_1,
        'gwas_df_2': gwas_df_2,
        'Sigma_gamma_1': Sigma_gamma_1,
        'Sigma_gamma_2': Sigma_gamma_2,
    }


def build_directed_dgp(snp_df, S):
    """Directed DGP: trait 2 inherits trait 1's full architecture (signal₂ = λ·signal₁ + γ₂)."""
    p_1, h2_1, alpha_1 = 0.05, 0.2, -0.5
    p_2, h2_2, alpha_2 = 0.05, 0.08, -0.5

    gamma_1, mask_1 = sample_effects_with_architecture(S, p_1, h2_1, alpha_1)
    gamma_2, mask_2 = sample_effects_with_architecture(S, p_2, h2_2, alpha_2)
    print(f"  Trait 1 (γ₁): {mask_1.sum()} causal SNPs")
    print(f"  Trait 2 indep (γ₂): {mask_2.sum()} causal SNPs")

    signal_1, Sigma_gamma_1 = compute_gwas_signal(snp_df, gamma_1, SHRINK_CORR)
    signal_2_indep, Sigma_gamma_2_indep = compute_gwas_signal(snp_df, gamma_2, SHRINK_CORR)
    signal_2 = LAMBDA_TRUE * signal_1 + signal_2_indep
    Sigma_gamma_2 = LAMBDA_TRUE * Sigma_gamma_1 + Sigma_gamma_2_indep

    return assemble_dgp(snp_df, signal_1, signal_2, Sigma_gamma_1, Sigma_gamma_2)


def build_shared_dgp(snp_df, S):
    """Shared DGP: a common factor γ_s loads on trait 1 (λ₁=1) and trait 2 (λ)."""
    p_s, h2_s, alpha_s = 0.05, 0.15, -0.5
    p_1, h2_1, alpha_1 = 0.02, 0.05, -0.5
    p_2, h2_2, alpha_2 = 0.03, 0.10, -0.5

    gamma_s, mask_s = sample_effects_with_architecture(S, p_s, h2_s, alpha_s)
    gamma_1, mask_1 = sample_effects_with_architecture(S, p_1, h2_1, alpha_1)
    gamma_2, mask_2 = sample_effects_with_architecture(S, p_2, h2_2, alpha_2)
    print(f"  Shared (γ_s): {mask_s.sum()} causal SNPs")
    print(f"  Trait 1 indep (γ₁): {mask_1.sum()} causal SNPs")
    print(f"  Trait 2 indep (γ₂): {mask_2.sum()} causal SNPs")

    signal_s, Sigma_gamma_s = compute_gwas_signal(snp_df, gamma_s, SHRINK_CORR)
    signal_1_indep, Sigma_gamma_1_indep = compute_gwas_signal(snp_df, gamma_1, SHRINK_CORR)
    signal_2_indep, Sigma_gamma_2_indep = compute_gwas_signal(snp_df, gamma_2, SHRINK_CORR)

    signal_1 = signal_s + signal_1_indep
    Sigma_gamma_1 = Sigma_gamma_s + Sigma_gamma_1_indep
    signal_2 = LAMBDA_TRUE * signal_s + signal_2_indep
    Sigma_gamma_2 = LAMBDA_TRUE * Sigma_gamma_s + Sigma_gamma_2_indep

    return assemble_dgp(snp_df, signal_1, signal_2, Sigma_gamma_1, Sigma_gamma_2)


def run_comparison(label, dgp):
    """Run directed, shared and MTAG+single-trait Bpred on one DGP; return R² table."""
    merged_df = dgp['merged_df']
    Sigma_gamma_1 = dgp['Sigma_gamma_1']
    Sigma_gamma_2 = dgp['Sigma_gamma_2']

    print("\n" + "=" * 80)
    print(f"[{label}] Training bpred_directed")
    print("=" * 80)
    dir_config = bpred_directed.BpredDirectedConfig(
        burn_in=BURN_IN, num_iter=NUM_ITER, num_chains=NUM_CHAINS,
        shrink_corr=SHRINK_CORR, enable_qc=False
    )
    dir_results = bpred_directed.bpred_directed(merged_df, config=dir_config)
    R2_dir_1 = get_validation_R2(dir_results['weights_1'], Sigma_gamma_1, dir_results['pgs_1_var'])
    R2_dir_2 = get_validation_R2(dir_results['weights_2'], Sigma_gamma_2, dir_results['pgs_2_var'])

    print("\n" + "=" * 80)
    print(f"[{label}] Training bpred_shared")
    print("=" * 80)
    sh_config = bpred_shared.BpredSharedConfig(
        burn_in=BURN_IN, num_iter=NUM_ITER, num_chains=NUM_CHAINS,
        shrink_corr=SHRINK_CORR, enable_qc=False
    )
    sh_results = bpred_shared.bpred_shared(merged_df, config=sh_config)
    R2_sh_1 = get_validation_R2(sh_results['weights_1'], Sigma_gamma_1, sh_results['pgs_1_var'])
    R2_sh_2 = get_validation_R2(sh_results['weights_2'], Sigma_gamma_2, sh_results['pgs_2_var'])

    print("\n" + "=" * 80)
    print(f"[{label}] Running MTAG + single-trait Bpred")
    print("=" * 80)
    mtag_t1_df, mtag_t2_df = mtag.run_mtag([dgp['gwas_df_1'], dgp['gwas_df_2']])
    bpred_config = bpred.BpredConfig(
        burn_in=BURN_IN, num_iter=NUM_ITER, num_chains=NUM_CHAINS,
        shrink_corr=SHRINK_CORR, enable_qc=False
    )
    print("\nTraining single-trait Bpred on MTAG trait 1...")
    mtag_bpred_1 = bpred.bpred(mtag_t1_df, bpred_config)
    print("\nTraining single-trait Bpred on MTAG trait 2...")
    mtag_bpred_2 = bpred.bpred(mtag_t2_df, bpred_config)
    full_ldref_ids = dgp['gwas_df_1']['ldref_id'].values
    R2_mtag_1 = mtag_bpred_R2(mtag_bpred_1, mtag_t1_df, full_ldref_ids, Sigma_gamma_1)
    R2_mtag_2 = mtag_bpred_R2(mtag_bpred_2, mtag_t2_df, full_ldref_ids, Sigma_gamma_2)

    return {
        'directed': (R2_dir_1, R2_dir_2),
        'shared': (R2_sh_1, R2_sh_2),
        'mtag': (R2_mtag_1, R2_mtag_2),
    }


def print_r2_table(label, r2):
    print("\n" + "=" * 80)
    print(f"[{label}] Validation R² Comparison")
    print("=" * 80)
    print(f"                       Trait 1      Trait 2")
    print(f"  bpred_directed:      {r2['directed'][0]:.4f}       {r2['directed'][1]:.4f}")
    print(f"  bpred_shared:        {r2['shared'][0]:.4f}       {r2['shared'][1]:.4f}")
    print(f"  MTAG + Bpred single: {r2['mtag'][0]:.4f}       {r2['mtag'][1]:.4f}")
    print("=" * 80)


def main():
    print("=" * 80)
    print("Two-Trait Comparison (shared vs directed vs MTAG), both DGPs")
    print("=" * 80)
    print(f"\nCommon: λ = {LAMBDA_TRUE}, ρ = {RHO_TRUE}, "
          f"N₁ = {N_SAMPLES_1:,}, N₂ = {N_SAMPLES_2:,}")

    print("\nLoading reference data...")
    snp_df = ldref.get_ldref_snp_df()
    af = snp_df['af'].to_numpy(dtype='float32')
    S = compute_S_from_af(af)
    print(f"  {len(snp_df)} SNPs")

    print("\n>>> Directed DGP")
    directed_r2 = run_comparison("Directed DGP", build_directed_dgp(snp_df, S))

    print("\n>>> Shared DGP")
    shared_r2 = run_comparison("Shared DGP", build_shared_dgp(snp_df, S))

    print_r2_table("Directed DGP", directed_r2)
    print_r2_table("Shared DGP", shared_r2)


if __name__ == "__main__":
    main()
