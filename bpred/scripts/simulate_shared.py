"""
Two-Trait Simulation Validation (Three-Gamma Model)

Train and validate bpred_shared on simulated GWAS data.
Uses true causal effects to compute expected validation R².

Model (λ₁=1 fixed):
- Trait 1: β̂₁ = S⁻¹ @ R @ S @ (γ_s + γ₁) + noise₁
- Trait 2: β̂₂ = S⁻¹ @ R @ S @ (λ·γ_s + γ₂) + noise₂

Where γ_s, γ₁, γ₂ are sampled independently with different architectures.
"""

import numpy as np
import pandas as pd
import threadpoolctl
threadpoolctl.threadpool_limits(limits=1, user_api='blas')

from ..core import ldref
from ..core import bpred_shared
from ..simulation.simulate_gwas import (
    sample_effects_with_architecture,
    compute_gwas_signal,
    sample_gwas_noise,
    build_gwas_df,
    compute_S_from_af
)


def get_validation_R2(weights, Sigma_gamma, pgs_var):
    """
    Compute expected validation R² using true causal effects.

    R² = (weights' @ Σ @ gamma)² / pgs_var
    """
    cov = np.dot(weights, Sigma_gamma)
    R2 = cov**2 / pgs_var if pgs_var > 0 else 0.0
    return R2


def main():
    print("=" * 80)
    print("Two-Trait Bpred Simulation Validation (Three-Gamma Model)")
    print("=" * 80)

    # Shared component parameters
    p_s = 0.05
    h2_s = 0.15
    alpha_s = -0.5

    # Trait 1 independent component parameters
    p_1 = 0.02
    h2_1_indep = 0.05
    alpha_1 = -0.5

    # Trait 2 independent component parameters
    p_2 = 0.03
    h2_2_indep = 0.1
    alpha_2 = -0.5

    # Cross-trait parameters
    lambda_true = 0.64
    rho_true = 0.2

    # GWAS sample sizes
    n_samples_1 = 250_000
    n_samples_2 = 3_000_000

    shrink_corr = 0.99

    print(f"\nShared component: p = {p_s}, h² = {h2_s}, α = {alpha_s}")
    print(f"Trait 1 independent: p = {p_1}, h² = {h2_1_indep}, α = {alpha_1}")
    print(f"Trait 2 independent: p = {p_2}, h² = {h2_2_indep}, α = {alpha_2}")
    print(f"Cross-trait: λ = {lambda_true}, ρ = {rho_true}")
    print(f"Sample sizes: N₁ = {n_samples_1:,}, N₂ = {n_samples_2:,}")

    # Load reference data
    print("\nLoading reference data...")
    snp_df = ldref.get_ldref_snp_df()

    af = snp_df['af'].to_numpy(dtype='float32')
    S = compute_S_from_af(af)
    print(f"  {len(snp_df)} SNPs")

    # Sample effects for three gamma vectors
    print("\nSampling effects...")
    gamma_s, causal_mask_s = sample_effects_with_architecture(S, p_s, h2_s, alpha_s)
    gamma_1, causal_mask_1 = sample_effects_with_architecture(S, p_1, h2_1_indep, alpha_1)
    gamma_2, causal_mask_2 = sample_effects_with_architecture(S, p_2, h2_2_indep, alpha_2)
    print(f"  Shared: {causal_mask_s.sum()} causal SNPs")
    print(f"  Trait 1 independent: {causal_mask_1.sum()} causal SNPs")
    print(f"  Trait 2 independent: {causal_mask_2.sum()} causal SNPs")

    # Compute signals
    print("\nComputing signals...")
    signal_s, Sigma_gamma_s = compute_gwas_signal(snp_df, gamma_s, shrink_corr)
    signal_1_indep, Sigma_gamma_1_indep = compute_gwas_signal(snp_df, gamma_1, shrink_corr)
    signal_2_indep, Sigma_gamma_2_indep = compute_gwas_signal(snp_df, gamma_2, shrink_corr)

    # Trait 1 signal = γ_s + γ₁ (λ₁ = 1)
    signal_1 = signal_s + signal_1_indep
    Sigma_gamma_1 = Sigma_gamma_s + Sigma_gamma_1_indep

    # Trait 2 signal = λ·γ_s + γ₂
    signal_2 = lambda_true * signal_s + signal_2_indep
    Sigma_gamma_2 = lambda_true * Sigma_gamma_s + Sigma_gamma_2_indep

    # Sample noise with correlation rho
    print("\nSampling noise...")
    raw_noise_1 = sample_gwas_noise(snp_df)
    raw_noise_2_indep = sample_gwas_noise(snp_df)
    raw_noise_2 = rho_true * raw_noise_1 + np.sqrt(1 - rho_true**2) * raw_noise_2_indep

    # Build GWAS dataframes
    print("\nBuilding GWAS dataframes...")
    gwas_df_1 = build_gwas_df(snp_df, signal_1, raw_noise_1, n_samples_1)
    gwas_df_2 = build_gwas_df(snp_df, signal_2, raw_noise_2, n_samples_2)

    # Merge into two-trait format
    merged_df = snp_df[['ldref_id', 'chr', 'pos_hg19', 'af']].copy()
    merged_df['beta_1'] = gwas_df_1['beta'].values
    merged_df['se_1'] = gwas_df_1['se'].values
    merged_df['N_eff_1'] = gwas_df_1['N_eff'].values
    merged_df['beta_2'] = gwas_df_2['beta'].values
    merged_df['se_2'] = gwas_df_2['se'].values
    merged_df['N_eff_2'] = gwas_df_2['N_eff'].values

    # Compute realized h² values
    realized_h2_s = np.sum(gamma_s**2 * S**2)
    realized_h2_1_indep = np.sum(gamma_1**2 * S**2)
    realized_h2_2_indep = np.sum(gamma_2**2 * S**2)
    realized_h2_1_total = realized_h2_s + realized_h2_1_indep  # λ₁ = 1
    realized_h2_2_total = lambda_true**2 * realized_h2_s + realized_h2_2_indep

    print(f"\n  Realized h²_s = {realized_h2_s:.4f}")
    print(f"  Realized h²₁ (independent) = {realized_h2_1_indep:.4f}")
    print(f"  Realized h²₁ (total) = {realized_h2_1_total:.4f}")
    print(f"  Realized h²₂ (independent) = {realized_h2_2_indep:.4f}")
    print(f"  Realized h²₂ (total) = {realized_h2_2_total:.4f}")

    # Train bpred_shared
    print("\n" + "=" * 80)
    print("Training Bpred Two-Trait (Three-Gamma)")
    print("=" * 80)

    config = bpred_shared.BpredSharedConfig(
        burn_in=400,
        num_iter=100,
        num_chains=4,
        shrink_corr=shrink_corr,
        enable_qc=False
    )

    results = bpred_shared.bpred_shared(merged_df, config=config)

    # Compute validation R² using true effects
    R2_1 = get_validation_R2(results['weights_1'], Sigma_gamma_1, results['pgs_1_var'])
    R2_2 = get_validation_R2(results['weights_2'], Sigma_gamma_2, results['pgs_2_var'])

    # Results summary
    print("\n" + "=" * 80)
    print("Results Summary")
    print("=" * 80)

    print("\nShared component:")
    print(f"  True:      h² = {h2_s}, p = {p_s}, α = {alpha_s}")
    print(f"  Estimated: h² = {results['h2_s_est']['mean']:.4f} [{results['h2_s_est']['ci_lower']:.4f}, {results['h2_s_est']['ci_upper']:.4f}]")
    print(f"             p  = {results['p_s_est']['mean']:.4f} [{results['p_s_est']['ci_lower']:.4f}, {results['p_s_est']['ci_upper']:.4f}]")
    print(f"             α  = {results['alpha_s_est']['mean']:.4f} [{results['alpha_s_est']['ci_lower']:.4f}, {results['alpha_s_est']['ci_upper']:.4f}]")

    print("\nTrait 1 independent:")
    print(f"  True:      h² = {h2_1_indep}, p = {p_1}, α = {alpha_1}")
    print(f"  Estimated: h² = {results['h2_1_indep_est']['mean']:.4f} [{results['h2_1_indep_est']['ci_lower']:.4f}, {results['h2_1_indep_est']['ci_upper']:.4f}]")
    print(f"             p  = {results['p_1_est']['mean']:.4f} [{results['p_1_est']['ci_lower']:.4f}, {results['p_1_est']['ci_upper']:.4f}]")
    print(f"             α  = {results['alpha_1_est']['mean']:.4f} [{results['alpha_1_est']['ci_lower']:.4f}, {results['alpha_1_est']['ci_upper']:.4f}]")

    print("\nTrait 2 independent:")
    print(f"  True:      h² = {h2_2_indep}, p = {p_2}, α = {alpha_2}")
    print(f"  Estimated: h² = {results['h2_2_indep_est']['mean']:.4f} [{results['h2_2_indep_est']['ci_lower']:.4f}, {results['h2_2_indep_est']['ci_upper']:.4f}]")
    print(f"             p  = {results['p_2_est']['mean']:.4f} [{results['p_2_est']['ci_lower']:.4f}, {results['p_2_est']['ci_upper']:.4f}]")
    print(f"             α  = {results['alpha_2_est']['mean']:.4f} [{results['alpha_2_est']['ci_lower']:.4f}, {results['alpha_2_est']['ci_upper']:.4f}]")

    print("\nCross-trait parameters:")
    print(f"  True:      λ = {lambda_true}, ρ = {rho_true}")
    print(f"  Estimated: λ  = {results['lambda_est']['mean']:.4f} [{results['lambda_est']['ci_lower']:.4f}, {results['lambda_est']['ci_upper']:.4f}]")
    print(f"             ρ  = {results['rho_est']['mean']:.4f} [{results['rho_est']['ci_lower']:.4f}, {results['rho_est']['ci_upper']:.4f}]")

    print("\nTrait totals:")
    print(f"  Trait 1: h² = {results['h2_1_est']['mean']:.4f} (true {realized_h2_1_total:.4f}), PGS var = {results['pgs_1_var']:.4f}, R² = {R2_1:.4f}")
    print(f"  Trait 2: h² = {results['h2_2_est']['mean']:.4f} (true {realized_h2_2_total:.4f}), PGS var = {results['pgs_2_var']:.4f}, R² = {R2_2:.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
