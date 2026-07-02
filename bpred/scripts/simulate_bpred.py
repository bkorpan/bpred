"""
Train and validate Bpred on simulated GWAS data.

Uses true causal effects (gamma) to compute expected validation R²
instead of a noisy validation GWAS.
"""

import numpy as np
import threadpoolctl
threadpoolctl.threadpool_limits(limits=1, user_api='blas')

from ..core import ldref
from ..core import bpred
from ..simulation.simulate_gwas import (
    simulate_gwas,
    compute_S_from_af,
    compute_gwas_signal
)


def get_validation_R2(weights, Sigma_gamma, pgs_var):
    """
    Compute expected validation R² using true causal effects.

    R² = (weights' @ Σ @ gamma)² / pgs_var

    Parameters:
    -----------
    weights : np.ndarray
        Posterior mean effect sizes
    Sigma_gamma : np.ndarray
        Precomputed Σ @ gamma = S @ R @ S @ gamma from simulation
    pgs_var : float
        PGS variance = weights' @ Σ @ weights

    Returns:
    --------
    R2 : float
        Expected prediction accuracy (R²)
    """
    cov = np.dot(weights, Sigma_gamma)
    R2 = cov**2 / pgs_var if pgs_var > 0 else 0.0
    return R2


def main():
    print("=" * 80)
    print("Bpred Simulation Validation")
    print("=" * 80)

    # Simulation parameters
    p = 0.05           # proportion of SNPs causal
    h2 = 0.2           # heritability
    alpha = -0.5       # frequency-dependence parameter
    n_samples = 250000 # GWAS sample size

    print(f"\nSimulation parameters:")
    print(f"  p = {p}")
    print(f"  h² = {h2}")
    print(f"  α = {alpha}")
    print(f"  N = {n_samples}")

    # Load reference data
    print("\nLoading reference data...")
    snp_df = ldref.get_ldref_snp_df()
    print(f"  {len(snp_df)} SNPs")

    # Simulate GWAS
    print("\nSimulating GWAS...")
    gwas_df, gamma, causal_mask, Sigma_gamma = simulate_gwas(
        snp_df, p, h2, alpha, n_samples
    )

    # Compute realized h²
    S = compute_S_from_af(gwas_df['af'].to_numpy())
    realized_h2 = np.sum(gamma**2 * S**2)
    print(f"\n  Realized h² = {realized_h2:.4f}")

    # Train bpred
    print("\n" + "=" * 80)
    print("Training Bpred")
    print("=" * 80)

    config = bpred.BpredConfig(
        burn_in=400,
        num_iter=100,
        num_chains=4,
        shrink_corr=0.99,
        enable_qc=False  # Disable QC for simulated data
    )

    bpred_results = bpred.bpred(gwas_df, config)

    # Compute bpred validation R²
    R2_bpred = get_validation_R2(
        bpred_results['weights'], Sigma_gamma, bpred_results['pgs_var']
    )

    # Results summary
    print("\n" + "=" * 80)
    print("Results Summary")
    print("=" * 80)

    print(f"\nTrue parameters:")
    print(f"  h² = {h2}")
    print(f"  p  = {p}")
    print(f"  α  = {alpha}")

    print(f"\nBpred estimates:")
    print(f"  h² = {bpred_results['h2_est']['mean']:.4f} [{bpred_results['h2_est']['ci_lower']:.4f}, {bpred_results['h2_est']['ci_upper']:.4f}]")
    print(f"  p  = {bpred_results['p_est']['mean']:.4f} [{bpred_results['p_est']['ci_lower']:.4f}, {bpred_results['p_est']['ci_upper']:.4f}]")
    print(f"  α  = {bpred_results['alpha_est']['mean']:.4f} [{bpred_results['alpha_est']['ci_lower']:.4f}, {bpred_results['alpha_est']['ci_upper']:.4f}]")
    print(f"  PGS variance = {bpred_results['pgs_var']:.4f}")
    print(f"  Validation R² = {R2_bpred:.4f}")

    print("=" * 80)


if __name__ == "__main__":
    main()
