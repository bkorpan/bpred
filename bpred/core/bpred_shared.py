"""
Bpred Two-Trait: Bayesian PGS training with three-gamma shared-effects model

Three effect vectors:
- γ_s: shared causal effects (affect both traits)
- γ₁: trait-1-independent effects
- γ₂: trait-2-independent effects

Model (λ₁=1 fixed for identifiability):
- Trait 1: β̂₁ = S⁻¹RS(γ_s + γ₁) + noise₁
- Trait 2: β̂₂ = S⁻¹RS(λ·γ_s + γ₂) + noise₂

All three gamma vectors have independent spike-and-slab priors with own (p, α, σ²).
This gives 8 causal configurations per SNP.

Cross-trait parameters:
- λ (how shared effects scale into trait 2)
- ρ (sample correlation between GWAS errors)
"""

import numpy as np
import pandas as pd
import time
from typing import Tuple, Dict, List, Optional
from collections import namedtuple
from dataclasses import dataclass
import numba
from scipy.optimize import minimize

from . import ldref
from .block_ld import solve_rinv_blocks
from .bpred import (compute_pgs_var, _update_alpha_sigma2, _laplace_draw_2d,
                    _blas_single_threaded)


@dataclass
class BpredSharedConfig:
    """Configuration for two-trait Bpred algorithm (three-gamma model)"""
    # Sampling parameters
    burn_in: int = 500
    num_iter: int = 500

    # Chain parameters
    num_chains: int = 30
    vec_p_init: Optional[np.ndarray] = None
    h2_init: Optional[List[float]] = None  # [h2_shared, h2_trait1_indep, h2_trait2_indep]
    num_threads: int = -1
    seed: Optional[int] = None  # RNG seed for reproducible runs (None = nondeterministic)

    # Robustness parameters
    shrink_corr: float = 1.0

    # Parameter bounds (reused for all three gamma vectors)
    p_bounds: Tuple[float, float] = (1e-5, 0.99)
    alpha_bounds: Tuple[float, float] = (-1.0, 0)

    # Cross-trait parameter bounds
    lambda_bounds: Tuple[float, float] = (-2.0, 2.0)
    rho_bounds: Tuple[float, float] = (-0.95, 0.95)

    # Hyperparameter sampling: draw (α, σ²), (λ, ρ) and p from their conditional
    # posteriors each iteration instead of using point estimates.
    sample_hyperparams: bool = False

    # SNP QC parameters
    enable_qc: bool = True
    qc_min_sd_ratio: float = 0.5
    qc_max_sd_offset: float = 0.1
    qc_min_sd_ss: float = 0.1
    qc_min_sd_ref: float = 0.05

    def __post_init__(self):
        if self.vec_p_init is None:
            self.vec_p_init = np.full(self.num_chains, 0.01, dtype='float32')
        if self.h2_init is None:
            self.h2_init = [0.05, 0.05, 0.05]


# ============================================================================
# Numba Helper Functions (Bayes factors and posterior sampling)
# ============================================================================

@numba.njit(fastmath=True)
def _compute_log_bf_for_config(
        r1, r2, log_det_lik, quad_null,
        prec_11, prec_22, prec_12,
        var_lik_1, var_lik_2, cov_lik,
        prior_cov_11, prior_cov_22, prior_cov_12
):
    """Compute log BF for one config given its prior covariance contribution."""
    cov_marg_11 = var_lik_1 + prior_cov_11
    cov_marg_22 = var_lik_2 + prior_cov_22
    cov_marg_12 = cov_lik + prior_cov_12

    det_marg = cov_marg_11 * cov_marg_22 - cov_marg_12 * cov_marg_12
    if det_marg < 1e-20:
        det_marg = np.float32(1e-20)

    inv_scale = np.float32(1.0) / det_marg
    pm_11 = cov_marg_22 * inv_scale
    pm_22 = cov_marg_11 * inv_scale
    pm_12 = -cov_marg_12 * inv_scale

    quad = pm_11 * r1 * r1 + np.float32(2.0) * pm_12 * r1 * r2 + pm_22 * r2 * r2
    return np.float32(0.5) * (log_det_lik - np.log(det_marg) + quad_null - quad)


@numba.njit(fastmath=True)
def _compute_log_bayes_factors(
        r1, r2, var_lik_1, var_lik_2, cov_lik,
        var_prior_s, var_prior_1, var_prior_2, lam1, lam
):
    """
    Compute log Bayes factors for 8 causal configurations (c_s, c_1, c_2).

    Config ordering:
      0: (0,0,0)  1: (1,0,0)  2: (0,1,0)  3: (0,0,1)
      4: (1,1,0)  5: (1,0,1)  6: (0,1,1)  7: (1,1,1)

    Returns 8 floats.
    """
    det_lik = var_lik_1 * var_lik_2 - cov_lik * cov_lik
    if det_lik < 1e-20:
        det_lik = np.float32(1e-20)

    log_det_lik = np.log(det_lik)
    inv_scale = np.float32(1.0) / det_lik
    prec_11 = var_lik_2 * inv_scale
    prec_22 = var_lik_1 * inv_scale
    prec_12 = -cov_lik * inv_scale

    quad_null = prec_11 * r1 * r1 + np.float32(2.0) * prec_12 * r1 * r2 + prec_22 * r2 * r2

    # Precompute shared building blocks
    lam_sq_vps = lam * lam * var_prior_s
    lam_vps = lam * var_prior_s  # lam1 = 1

    # Config 0: (0,0,0) — null
    bf0 = np.float32(0.0)

    # Config 1: (1,0,0) — shared only
    bf1 = _compute_log_bf_for_config(
        r1, r2, log_det_lik, quad_null, prec_11, prec_22, prec_12,
        var_lik_1, var_lik_2, cov_lik,
        var_prior_s, lam_sq_vps, lam_vps
    )

    # Config 2: (0,1,0) — trait-1-independent only
    bf2 = _compute_log_bf_for_config(
        r1, r2, log_det_lik, quad_null, prec_11, prec_22, prec_12,
        var_lik_1, var_lik_2, cov_lik,
        var_prior_1, np.float32(0.0), np.float32(0.0)
    )

    # Config 3: (0,0,1) — trait-2-independent only
    bf3 = _compute_log_bf_for_config(
        r1, r2, log_det_lik, quad_null, prec_11, prec_22, prec_12,
        var_lik_1, var_lik_2, cov_lik,
        np.float32(0.0), var_prior_2, np.float32(0.0)
    )

    # Config 4: (1,1,0) — shared + trait-1-independent
    bf4 = _compute_log_bf_for_config(
        r1, r2, log_det_lik, quad_null, prec_11, prec_22, prec_12,
        var_lik_1, var_lik_2, cov_lik,
        var_prior_s + var_prior_1, lam_sq_vps, lam_vps
    )

    # Config 5: (1,0,1) — shared + trait-2-independent
    bf5 = _compute_log_bf_for_config(
        r1, r2, log_det_lik, quad_null, prec_11, prec_22, prec_12,
        var_lik_1, var_lik_2, cov_lik,
        var_prior_s, lam_sq_vps + var_prior_2, lam_vps
    )

    # Config 6: (0,1,1) — both independent
    bf6 = _compute_log_bf_for_config(
        r1, r2, log_det_lik, quad_null, prec_11, prec_22, prec_12,
        var_lik_1, var_lik_2, cov_lik,
        var_prior_1, var_prior_2, np.float32(0.0)
    )

    # Config 7: (1,1,1) — all three active
    bf7 = _compute_log_bf_for_config(
        r1, r2, log_det_lik, quad_null, prec_11, prec_22, prec_12,
        var_lik_1, var_lik_2, cov_lik,
        var_prior_s + var_prior_1, lam_sq_vps + var_prior_2, lam_vps
    )

    return bf0, bf1, bf2, bf3, bf4, bf5, bf6, bf7


@numba.njit(fastmath=True)
def _sample_configuration(bf0, bf1, bf2, bf3, bf4, bf5, bf6, bf7,
                              p_s, p_1, p_2, uniform_sample):
    """Sample causal configuration from posterior over 8 configs. Returns 0-7."""
    log_ps = np.log(p_s)
    log_1ps = np.log(np.float32(1.0) - p_s)
    log_p1 = np.log(p_1)
    log_1p1 = np.log(np.float32(1.0) - p_1)
    log_p2 = np.log(p_2)
    log_1p2 = np.log(np.float32(1.0) - p_2)

    # log-prior for each config (c_s, c_1, c_2)
    lp0 = log_1ps + log_1p1 + log_1p2  # (0,0,0)
    lp1 = log_ps  + log_1p1 + log_1p2  # (1,0,0)
    lp2 = log_1ps + log_p1  + log_1p2  # (0,1,0)
    lp3 = log_1ps + log_1p1 + log_p2   # (0,0,1)
    lp4 = log_ps  + log_p1  + log_1p2  # (1,1,0)
    lp5 = log_ps  + log_1p1 + log_p2   # (1,0,1)
    lp6 = log_1ps + log_p1  + log_p2   # (0,1,1)
    lp7 = log_ps  + log_p1  + log_p2   # (1,1,1)

    # log-posterior = log-prior + log-BF
    lpost0 = lp0 + bf0
    lpost1 = lp1 + bf1
    lpost2 = lp2 + bf2
    lpost3 = lp3 + bf3
    lpost4 = lp4 + bf4
    lpost5 = lp5 + bf5
    lpost6 = lp6 + bf6
    lpost7 = lp7 + bf7

    max_log = lpost0
    for v in (lpost1, lpost2, lpost3, lpost4, lpost5, lpost6, lpost7):
        if v > max_log:
            max_log = v

    e0 = np.exp(lpost0 - max_log)
    e1 = np.exp(lpost1 - max_log)
    e2 = np.exp(lpost2 - max_log)
    e3 = np.exp(lpost3 - max_log)
    e4 = np.exp(lpost4 - max_log)
    e5 = np.exp(lpost5 - max_log)
    e6 = np.exp(lpost6 - max_log)
    e7 = np.exp(lpost7 - max_log)

    total = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7
    inv_total = np.float32(1.0) / total

    cum = e0 * inv_total
    if uniform_sample < cum:
        return 0
    cum += e1 * inv_total
    if uniform_sample < cum:
        return 1
    cum += e2 * inv_total
    if uniform_sample < cum:
        return 2
    cum += e3 * inv_total
    if uniform_sample < cum:
        return 3
    cum += e4 * inv_total
    if uniform_sample < cum:
        return 4
    cum += e5 * inv_total
    if uniform_sample < cum:
        return 5
    cum += e6 * inv_total
    if uniform_sample < cum:
        return 6
    return 7


@numba.njit(fastmath=True)
def _sample_effects_1d(r1, r2, Sinv_11, Sinv_22, Sinv_12,
                        v1, v2, var_prior, normal_sample):
    """
    Generic 1D effect sampler for a single active gamma with design vector (v1, v2).

    Used for configs 1 (1,0,0), 2 (0,1,0), 3 (0,0,1).
    Returns the sampled scalar effect.
    """
    # v' Σ⁻¹ v
    vSinv_v = v1 * (Sinv_11 * v1 + Sinv_12 * v2) + v2 * (Sinv_12 * v1 + Sinv_22 * v2)

    # v' Σ⁻¹ r
    vSinv_r = v1 * (Sinv_11 * r1 + Sinv_12 * r2) + v2 * (Sinv_12 * r1 + Sinv_22 * r2)

    post_prec = vSinv_v + np.float32(1.0) / var_prior
    post_var = np.float32(1.0) / post_prec
    post_mean = post_var * vSinv_r

    return post_mean + normal_sample * np.sqrt(post_var)


@numba.njit(fastmath=True)
def _sample_effects_2d(r1, r2, Sinv_11, Sinv_22, Sinv_12,
                        a11, a12, a21, a22,
                        var_prior_a, var_prior_b,
                        normal_sample_1, normal_sample_2):
    """
    Generic 2D effect sampler with 2×2 design matrix A = [[a11,a12],[a21,a22]].

    Used for configs 4 (1,1,0), 5 (1,0,1), 6 (0,1,1).
    Returns (g_a, g_b).
    """
    # A' Σ⁻¹: first compute Σ⁻¹ A
    SA_11 = Sinv_11 * a11 + Sinv_12 * a21
    SA_12 = Sinv_11 * a12 + Sinv_12 * a22
    SA_21 = Sinv_12 * a11 + Sinv_22 * a21
    SA_22 = Sinv_12 * a12 + Sinv_22 * a22

    # A' Σ⁻¹ A
    ATSA_11 = a11 * SA_11 + a21 * SA_21
    ATSA_12 = a11 * SA_12 + a21 * SA_22
    ATSA_21 = a12 * SA_11 + a22 * SA_21
    ATSA_22 = a12 * SA_12 + a22 * SA_22

    # Posterior precision = A'Σ⁻¹A + diag(1/vp_a, 1/vp_b)
    post_prec_11 = ATSA_11 + np.float32(1.0) / var_prior_a
    post_prec_22 = ATSA_22 + np.float32(1.0) / var_prior_b
    post_prec_12 = ATSA_12
    post_prec_21 = ATSA_21

    det_post_prec = post_prec_11 * post_prec_22 - post_prec_12 * post_prec_21
    if det_post_prec < 1e-20:
        det_post_prec = np.float32(1e-20)

    inv_det = np.float32(1.0) / det_post_prec
    post_cov_11 = post_prec_22 * inv_det
    post_cov_22 = post_prec_11 * inv_det
    post_cov_12 = -post_prec_12 * inv_det

    # A' Σ⁻¹ r
    Sinv_r_1 = Sinv_11 * r1 + Sinv_12 * r2
    Sinv_r_2 = Sinv_12 * r1 + Sinv_22 * r2
    AT_Sinv_r_1 = a11 * Sinv_r_1 + a21 * Sinv_r_2
    AT_Sinv_r_2 = a12 * Sinv_r_1 + a22 * Sinv_r_2

    post_mean_1 = post_cov_11 * AT_Sinv_r_1 + post_cov_12 * AT_Sinv_r_2
    post_mean_2 = post_cov_12 * AT_Sinv_r_1 + post_cov_22 * AT_Sinv_r_2

    # Cholesky for bivariate sampling
    L_11 = np.sqrt(post_cov_11)
    L_21 = post_cov_12 / L_11 if L_11 > 1e-10 else np.float32(0.0)
    L_22_sq = post_cov_22 - L_21 * L_21
    L_22 = np.sqrt(max(L_22_sq, np.float32(1e-20)))

    g_a = post_mean_1 + L_11 * normal_sample_1
    g_b = post_mean_2 + L_21 * normal_sample_1 + L_22 * normal_sample_2

    return g_a, g_b


@numba.njit(fastmath=True)
def _sample_effects_3d(r1, r2, Sinv_11, Sinv_22, Sinv_12,
                        lam1, lam, var_prior_s, var_prior_1, var_prior_2,
                        z1, z2, z3):
    """
    3D effect sampler for config 7 (1,1,1): all three gammas active.

    Design: A = [[λ₁, 1, 0], [λ₂, 0, 1]]
    Returns (g_s, g_1, g_2).
    """
    # A' Σ⁻¹: Σ⁻¹ A columns
    # col 1 of A = (λ₁, λ₂)
    SA_11 = Sinv_11 * lam1 + Sinv_12 * lam
    SA_21 = Sinv_12 * lam1 + Sinv_22 * lam
    # col 2 of A = (1, 0)
    SA_12 = Sinv_11
    SA_22 = Sinv_12
    # col 3 of A = (0, 1)
    SA_13 = Sinv_12
    SA_23 = Sinv_22

    # A' Σ⁻¹ A (3×3, symmetric)
    # row 1: A[:,0]' @ Σ⁻¹ @ A[:,j]  where A[:,0] = (λ₁, λ₂)
    Q_11 = lam1 * SA_11 + lam * SA_21  # (λ₁, λ₂) · col1
    Q_12 = lam1 * SA_12 + lam * SA_22  # (λ₁, λ₂) · col2
    Q_13 = lam1 * SA_13 + lam * SA_23  # (λ₁, λ₂) · col3
    # row 2: A[:,1]' = (1, 0)
    Q_22 = Sinv_11                       # (1, 0) · col2
    Q_23 = Sinv_12                       # (1, 0) · col3
    # row 3: A[:,2]' = (0, 1)
    Q_33 = Sinv_22                       # (0, 1) · col3

    # Posterior precision = Q + diag(1/vp_s, 1/vp_1, 1/vp_2)
    P_11 = Q_11 + np.float32(1.0) / var_prior_s
    P_22 = Q_22 + np.float32(1.0) / var_prior_1
    P_33 = Q_33 + np.float32(1.0) / var_prior_2
    P_12 = Q_12
    P_13 = Q_13
    P_23 = Q_23

    # 3×3 inverse via cofactors
    cof_11 = P_22 * P_33 - P_23 * P_23
    cof_12 = -(P_12 * P_33 - P_23 * P_13)
    cof_13 = P_12 * P_23 - P_22 * P_13
    cof_22 = P_11 * P_33 - P_13 * P_13
    cof_23 = -(P_11 * P_23 - P_12 * P_13)
    cof_33 = P_11 * P_22 - P_12 * P_12

    det_P = P_11 * cof_11 + P_12 * cof_12 + P_13 * cof_13
    if det_P < 1e-30:
        det_P = np.float32(1e-30)
    inv_det = np.float32(1.0) / det_P

    C_11 = cof_11 * inv_det
    C_12 = cof_12 * inv_det
    C_13 = cof_13 * inv_det
    C_22 = cof_22 * inv_det
    C_23 = cof_23 * inv_det
    C_33 = cof_33 * inv_det

    # A' Σ⁻¹ r
    Sinv_r_1 = Sinv_11 * r1 + Sinv_12 * r2
    Sinv_r_2 = Sinv_12 * r1 + Sinv_22 * r2
    rhs_1 = lam1 * Sinv_r_1 + lam * Sinv_r_2  # A[:,0]' Σ⁻¹ r = (λ₁,λ₂) · Σ⁻¹r
    rhs_2 = Sinv_r_1                              # A[:,1]' Σ⁻¹ r = (1,0) · Σ⁻¹r
    rhs_3 = Sinv_r_2                              # A[:,2]' Σ⁻¹ r = (0,1) · Σ⁻¹r

    # Posterior mean = C @ rhs
    m1 = C_11 * rhs_1 + C_12 * rhs_2 + C_13 * rhs_3
    m2 = C_12 * rhs_1 + C_22 * rhs_2 + C_23 * rhs_3
    m3 = C_13 * rhs_1 + C_23 * rhs_2 + C_33 * rhs_3

    # 3×3 Cholesky of posterior covariance C (symmetric positive definite)
    L_11 = np.sqrt(max(C_11, np.float32(1e-20)))
    L_21 = C_12 / L_11 if L_11 > 1e-10 else np.float32(0.0)
    L_31 = C_13 / L_11 if L_11 > 1e-10 else np.float32(0.0)
    L_22 = np.sqrt(max(C_22 - L_21 * L_21, np.float32(1e-20)))
    L_32 = (C_23 - L_31 * L_21) / L_22 if L_22 > 1e-10 else np.float32(0.0)
    L_33 = np.sqrt(max(C_33 - L_31 * L_31 - L_32 * L_32, np.float32(1e-20)))

    # Sample: g = mean + L @ z
    g_s = m1 + L_11 * z1
    g_1 = m2 + L_21 * z1 + L_22 * z2
    g_2 = m3 + L_31 * z1 + L_32 * z2 + L_33 * z3

    return g_s, g_1, g_2


# ============================================================================
# Numba kernel for per-SNP Gibbs updates (two-trait)
# ============================================================================

@numba.njit(parallel=True, fastmath=True)
def _gibbs_update_gammas(
        # Mutable state
        gamma_s_chains, gamma_1_chains, gamma_2_chains,
        causal_s_chains, causal_1_chains, causal_2_chains,
        residuals_1, residuals_2, pred_s,
        # Per-chain parameters (read-only)
        alpha_s_chains, sigma2_s_chains, p_s_chains,
        alpha_1_chains, sigma2_1_chains, p_1_chains,
        alpha_2_chains, sigma2_2_chains, p_2_chains,
        lambda_chains, rho_chains,
        # Read-only LD data (windowed: row i's band is [window_starts[i], +window_widths[i]))
        R_ld, block_sizes, block_starts, window_starts, window_widths, row_idxs,
        # Read-only GWAS data
        se_1, se_2, S, S_reciprocal,
        seeds
):
    """One Gibbs iteration of per-SNP gamma/causal updates, parallel over (chain, block)."""
    n_chains = gamma_s_chains.shape[0]
    n_blocks = block_sizes.shape[0]
    lam1 = np.float32(1.0)  # λ₁ = 1 fixed for identifiability

    for t in numba.prange(n_chains * n_blocks):
        c = t // n_blocks
        b = t % n_blocks
        m = block_sizes[b]
        block_start = block_starts[b]

        lam = lambda_chains[c]
        rho = rho_chains[c]
        a_s = alpha_s_chains[c]; s2_s = sigma2_s_chains[c]; pp_s = p_s_chains[c]
        a_1 = alpha_1_chains[c]; s2_1 = sigma2_1_chains[c]; pp_1 = p_1_chains[c]
        a_2 = alpha_2_chains[c]; s2_2 = sigma2_2_chains[c]; pp_2 = p_2_chains[c]

        np.random.seed(seeds[c, b])
        uniform_samples = np.random.rand(m).astype(np.float32)
        normal_samples_1 = np.random.randn(m).astype(np.float32)
        normal_samples_2 = np.random.randn(m).astype(np.float32)
        normal_samples_3 = np.random.randn(m).astype(np.float32)

        for r in range(m):
            i = block_start + r

            gs_old = gamma_s_chains[c, i]
            g1_old = gamma_1_chains[c, i]
            g2_old = gamma_2_chains[c, i]

            # Restore data residuals (add back current effects)
            r1 = residuals_1[c, i] + lam1 * gs_old + g1_old
            r2 = residuals_2[c, i] + lam * gs_old + g2_old

            # Likelihood covariance
            var_lik_1 = se_1[i] * se_1[i]
            var_lik_2 = se_2[i] * se_2[i]
            cov_lik = rho * se_1[i] * se_2[i]

            S_i = S[i]
            vps = s2_s * S_i ** (2 * a_s)
            vp1 = s2_1 * S_i ** (2 * a_1)
            vp2 = s2_2 * S_i ** (2 * a_2)

            # Compute log Bayes factors for 8 configurations
            bf0, bf1, bf2, bf3, bf4, bf5, bf6, bf7 = _compute_log_bayes_factors(
                r1, r2, var_lik_1, var_lik_2, cov_lik, vps, vp1, vp2, lam1, lam
            )

            # Sample configuration
            config = _sample_configuration(
                bf0, bf1, bf2, bf3, bf4, bf5, bf6, bf7,
                pp_s, pp_1, pp_2, uniform_samples[r]
            )

            # Precompute likelihood precision (shared across all sampling functions)
            det_lik = var_lik_1 * var_lik_2 - cov_lik * cov_lik
            if det_lik < 1e-20:
                det_lik = np.float32(1e-20)
            inv_scale = np.float32(1.0) / det_lik
            Sinv_11 = var_lik_2 * inv_scale
            Sinv_22 = var_lik_1 * inv_scale
            Sinv_12 = -cov_lik * inv_scale

            # Sample effects based on configuration
            gs_new = np.float32(0.0)
            g1_new = np.float32(0.0)
            g2_new = np.float32(0.0)
            is_causal_s = False
            is_causal_1 = False
            is_causal_2 = False

            if config == 0:  # (0,0,0)
                pass
            elif config == 1:  # (1,0,0) shared only
                gs_new = _sample_effects_1d(
                    r1, r2, Sinv_11, Sinv_22, Sinv_12,
                    lam1, lam, vps, normal_samples_1[r]
                )
                is_causal_s = True
            elif config == 2:  # (0,1,0) trait-1-indep only
                g1_new = _sample_effects_1d(
                    r1, r2, Sinv_11, Sinv_22, Sinv_12,
                    np.float32(1.0), np.float32(0.0), vp1, normal_samples_1[r]
                )
                is_causal_1 = True
            elif config == 3:  # (0,0,1) trait-2-indep only
                g2_new = _sample_effects_1d(
                    r1, r2, Sinv_11, Sinv_22, Sinv_12,
                    np.float32(0.0), np.float32(1.0), vp2, normal_samples_1[r]
                )
                is_causal_2 = True
            elif config == 4:  # (1,1,0) shared + trait-1-indep
                # A = [[λ₁, 1], [λ₂, 0]]
                gs_new, g1_new = _sample_effects_2d(
                    r1, r2, Sinv_11, Sinv_22, Sinv_12,
                    lam1, np.float32(1.0), lam, np.float32(0.0),
                    vps, vp1, normal_samples_1[r], normal_samples_2[r]
                )
                is_causal_s = True
                is_causal_1 = True
            elif config == 5:  # (1,0,1) shared + trait-2-indep
                # A = [[λ₁, 0], [λ₂, 1]]
                gs_new, g2_new = _sample_effects_2d(
                    r1, r2, Sinv_11, Sinv_22, Sinv_12,
                    lam1, np.float32(0.0), lam, np.float32(1.0),
                    vps, vp2, normal_samples_1[r], normal_samples_2[r]
                )
                is_causal_s = True
                is_causal_2 = True
            elif config == 6:  # (0,1,1) both independent
                # A = [[1, 0], [0, 1]]
                g1_new, g2_new = _sample_effects_2d(
                    r1, r2, Sinv_11, Sinv_22, Sinv_12,
                    np.float32(1.0), np.float32(0.0), np.float32(0.0), np.float32(1.0),
                    vp1, vp2, normal_samples_1[r], normal_samples_2[r]
                )
                is_causal_1 = True
                is_causal_2 = True
            else:  # config == 7: (1,1,1) all three
                gs_new, g1_new, g2_new = _sample_effects_3d(
                    r1, r2, Sinv_11, Sinv_22, Sinv_12,
                    lam1, lam, vps, vp1, vp2,
                    normal_samples_1[r], normal_samples_2[r], normal_samples_3[r]
                )
                is_causal_s = True
                is_causal_1 = True
                is_causal_2 = True

            # Update state
            gamma_s_chains[c, i] = gs_new
            gamma_1_chains[c, i] = g1_new
            gamma_2_chains[c, i] = g2_new
            causal_s_chains[c, i] = is_causal_s
            causal_1_chains[c, i] = is_causal_1
            causal_2_chains[c, i] = is_causal_2

            # Update residuals and pred_s for the LD block
            delta_s = gs_new - gs_old
            delta_1 = g1_new - g1_old
            delta_2 = g2_new - g2_old

            if delta_s != 0.0 or delta_1 != 0.0 or delta_2 != 0.0:
                ws = window_starts[i]
                ww = window_widths[i]
                rp = row_idxs[i]
                ld_S = R_ld[rp:rp + ww] * (S_i * S_reciprocal[ws:ws + ww])
                # trait 1: λ₁·γ_s + γ₁ ; trait 2: λ₂·γ_s + γ₂
                residuals_1[c, ws:ws + ww] -= ld_S * (lam1 * delta_s + delta_1)
                residuals_2[c, ws:ws + ww] -= ld_S * (lam * delta_s + delta_2)
                if delta_s != 0.0:
                    pred_s[c, ws:ws + ww] += ld_S * delta_s


# ============================================================================
# Parameter update functions (scipy-based)
# ============================================================================

def _lambda_rho_neg_ll(theta, A0, B0, C1, C2, E1, E2, F0, G12, G21, L, n_f):
    """
    Negative log-likelihood and gradient for (λ, ρ) with λ₁=1 fixed.

    ℓ = -n/2·log(1-ρ²) - (P₁+P₂-2ρP₁₂) / (2(1-ρ²))

    where P₁ is constant (λ₁=1), P₂ and P₁₂ depend on λ (= λ₂).
    """
    lam, rho = theta
    rho2 = rho * rho
    omr2 = 1.0 - rho2

    P1  = A0 - 2*E1 + C1  # λ₁=1
    P2  = B0 - 2*lam*E2 + lam*lam*C2
    P12 = F0 - lam*G12 - G21 + lam*L  # λ₁=1
    Q   = P1 + P2 - 2*rho*P12

    neg_ll = 0.5 * n_f * np.log(omr2) + Q / (2*omr2)

    dQ_dlam = -2*E2 + 2*lam*C2 - 2*rho*(-G12 + L)
    g_lam = dQ_dlam / (2*omr2)
    g_rho = -n_f*rho/omr2 + (rho*(P1+P2) - P12*(1+rho2)) / (omr2*omr2)

    return neg_ll, np.array([g_lam, g_rho])


SufficientStats = namedtuple('SufficientStats',
                             'A0 B0 C1 C2 E1 E2 F0 G12 G21 L')


def _compute_sufficient_stats(residuals_1_c, residuals_2_c, pred_s_c,
                               gamma_s_c, gamma_1_c, gamma_2_c,
                               se_1, se_2, u1, u2,
                               lambda_current):
    """Compute the 10 sufficient statistics for the (λ, ρ) likelihood (λ₁=1 fixed)."""
    r1 = (residuals_1_c + pred_s_c) / se_1  # λ₁ = 1
    r2 = (residuals_2_c + lambda_current * pred_s_c) / se_2

    Rinv_r1 = u1 - gamma_1_c / se_1
    Rinv_r2 = u2 - gamma_2_c / se_2
    Rinv_c1 = gamma_s_c / se_1
    Rinv_c2 = gamma_s_c / se_2
    c1 = pred_s_c / se_1
    c2 = pred_s_c / se_2

    return SufficientStats(
        A0=float(r1 @ Rinv_r1), B0=float(r2 @ Rinv_r2),
        C1=float(c1 @ Rinv_c1), C2=float(c2 @ Rinv_c2),
        E1=float(r1 @ Rinv_c1), E2=float(r2 @ Rinv_c2),
        F0=float(r1 @ Rinv_r2),
        G12=float(r1 @ Rinv_c2), G21=float(c1 @ Rinv_r2),
        L=float(c1 @ Rinv_c2),
    )


def _lambda_rho_hessian(theta, A0, B0, C1, C2, E1, E2, F0, G12, G21, L, n_f):
    """Hessian of the (λ, ρ) negative log-likelihood (shared model, λ₁=1)."""
    lam, rho = theta
    om = 1.0 - rho * rho
    P1 = A0 - 2*E1 + C1
    P2 = B0 - 2*lam*E2 + lam*lam*C2
    P12 = F0 - lam*G12 - G21 + lam*L
    Q = P1 + P2 - 2*rho*P12
    P12p = L - G12                             # dP12/dλ
    Ql = -2*E2 + 2*lam*C2 - 2*rho*P12p         # dQ/dλ
    H_ll = C2 / om
    H_lr = -P12p/om + rho*Ql/(om*om)
    H_rr = (-n_f*(1+rho*rho) + Q - 4*rho*P12)/(om*om) + 4*rho*rho*Q/(om**3)
    return np.array([[H_ll, H_lr], [H_lr, H_rr]])


def _update_lambda_rho(residuals_1_c, residuals_2_c, pred_s_c,
                        gamma_s_c, gamma_1_c, gamma_2_c,
                        se_1, se_2, u1, u2,
                        lambda_current, rho_current,
                        lambda_min, lambda_max, rho_min, rho_max, n_snps,
                        rng=None):
    """
    Joint update for (λ, ρ) (λ₁=1 fixed): scipy L-BFGS-B MLE, or a Laplace draw
    from the conditional posterior N(MLE, H⁻¹) when an rng is supplied.

    Computes 10 sufficient statistics from the current residuals and gammas,
    then minimizes the negative log-likelihood over (λ, ρ) jointly.

    Modifies residuals_2_c in place for lambda changes.
    Returns (lambda_2_new, rho_new).
    """
    ss = _compute_sufficient_stats(
        residuals_1_c, residuals_2_c, pred_s_c,
        gamma_s_c, gamma_1_c, gamma_2_c,
        se_1, se_2, u1, u2,
        lambda_current
    )
    n_f = float(n_snps)

    theta0 = np.array([float(lambda_current), float(rho_current)])
    bounds = [(lambda_min, lambda_max), (rho_min, rho_max)]

    result = minimize(
        _lambda_rho_neg_ll, theta0,
        args=(*ss, n_f),
        jac=True, method='L-BFGS-B', bounds=bounds,
        options={'maxiter': 20}
    )

    lam, rho = result.x
    if rng is not None:
        H = _lambda_rho_hessian(result.x, *ss, n_f)
        lam, rho = _laplace_draw_2d(
            result.x, H, ((lambda_min, lambda_max), (rho_min, rho_max)), rng
        )

    # Update residuals for lambda change (only trait 2 affected)
    delta_lam = np.float32(lam) - lambda_current
    if delta_lam != 0.0:
        residuals_2_c -= delta_lam * pred_s_c

    return np.float32(lam), np.float32(rho)


# ============================================================================
# Precomputation
# ============================================================================

def _precompute_Rinv_z(ld, z_1, z_2):
    """Precompute u_k = R⁻¹ẑ_k via an exact solve within each LD block.

    Uses the same block-diagonal LD as the Gibbs kernel (already shrunk if
    requested), so the R⁻¹z identity is consistent with the residual model.
    A small ridge is added for numerical stability.
    """
    u = solve_rinv_blocks(ld, np.column_stack([z_1, z_2]))
    return u[:, 0].copy(), u[:, 1].copy()


# ============================================================================
# Helper Functions
# ============================================================================

def qc_filter_snps_two_trait(gwas_df: pd.DataFrame,
                              ref_af_col: str = 'af',
                              min_sd_ratio: float = 0.5,
                              max_sd_offset: float = 0.1,
                              min_sd_ss: float = 0.1,
                              min_sd_ref: float = 0.05) -> Tuple[pd.DataFrame, Dict]:
    """
    Filter SNPs based on allele frequency consistency checks.

    Applies single-trait QC logic to each trait separately using its own N_eff,
    then keeps SNPs that pass QC for BOTH traits.
    """
    n_input = len(gwas_df)

    af = gwas_df[ref_af_col].to_numpy(dtype=np.float32)
    sd_ref = np.sqrt(2 * af * (1 - af))

    # Get N_eff for each trait
    n_eff_1 = gwas_df['N_eff_1'].to_numpy(dtype=np.float32)
    n_eff_2 = gwas_df['N_eff_2'].to_numpy(dtype=np.float32)

    se_1 = gwas_df['se_1'].to_numpy(dtype=np.float32)
    se_2 = gwas_df['se_2'].to_numpy(dtype=np.float32)

    # Compute sd_ss for each trait using its own N_eff
    sd_ss_1 = 1.0 / np.sqrt(n_eff_1 * se_1**2)
    sd_ss_2 = 1.0 / np.sqrt(n_eff_2 * se_2**2)

    # Apply QC to each trait separately
    is_bad_1 = (
        (sd_ss_1 < min_sd_ratio * sd_ref) |
        (sd_ss_1 > sd_ref + max_sd_offset) |
        (sd_ss_1 < min_sd_ss)
    )

    is_bad_2 = (
        (sd_ss_2 < min_sd_ratio * sd_ref) |
        (sd_ss_2 > sd_ref + max_sd_offset) |
        (sd_ss_2 < min_sd_ss)
    )

    # Also filter on reference AF
    is_bad_ref = (sd_ref < min_sd_ref)

    # Keep SNPs that pass QC for both traits
    is_bad = is_bad_1 | is_bad_2 | is_bad_ref

    n_bad = np.sum(is_bad)
    n_good = n_input - n_bad
    n_bad_1 = np.sum(is_bad_1)
    n_bad_2 = np.sum(is_bad_2)

    gwas_df_filtered = gwas_df[~is_bad].reset_index(drop=True)

    qc_stats = {
        'n_input': n_input,
        'n_filtered': n_bad,
        'n_retained': n_good,
        'pct_filtered': 100 * n_bad / n_input if n_input > 0 else 0,
        'n_filtered_trait1': n_bad_1,
        'n_filtered_trait2': n_bad_2,
    }

    return gwas_df_filtered, qc_stats


# ============================================================================
# Main Function
# ============================================================================

@_blas_single_threaded
def bpred_shared(gwas_df: pd.DataFrame,
                    config: Optional[BpredSharedConfig] = None) -> Dict:
    """
    Run two-trait Bpred algorithm with three-gamma shared-effects model.

    Parameters:
    -----------
    gwas_df : DataFrame with two-trait GWAS summary statistics
              Must have columns: ['ldref_id', 'chr', 'pos_hg19', 'beta_1', 'se_1',
                                  'beta_2', 'se_2', 'af', 'N_eff']
    config : BpredSharedConfig (optional)

    Returns:
    --------
    dict containing results for both traits and cross-trait parameters
    """
    if config is None:
        config = BpredSharedConfig()

    print(f"Running Bpred Two-Trait (3-gamma) with {config.num_chains} chains")
    print(f"GWAS: {len(gwas_df)} SNPs (before QC)")

    # QC filtering
    if config.enable_qc:
        print("\nRunning SNP QC filtering...")
        gwas_df, qc_stats = qc_filter_snps_two_trait(
            gwas_df,
            min_sd_ratio=config.qc_min_sd_ratio,
            max_sd_offset=config.qc_max_sd_offset,
            min_sd_ss=config.qc_min_sd_ss,
            min_sd_ref=config.qc_min_sd_ref
        )
        print(f"  Input SNPs: {qc_stats['n_input']:,}")
        print(f"  Filtered SNPs: {qc_stats['n_filtered']:,} ({qc_stats['pct_filtered']:.1f}%)")
        print(f"  Retained SNPs: {qc_stats['n_retained']:,}")
    else:
        print("\nQC filtering disabled")

    print(f"\nUsing {len(gwas_df)} SNPs for analysis")

    # Load block-diagonal LD
    print("\nLoading block-diagonal LD...")
    ld = ldref.get_block_ld(gwas_df)
    R = ld.array
    block_sizes = ld.sizes
    block_starts = ld.block_starts
    window_starts = ld.window_starts
    window_widths = ld.window_widths
    row_idxs = ld.row_idxs
    n_blocks = len(block_sizes)

    ld_memory_mb = R.nbytes / 1e6
    print(f"LD loaded: {ld.n_snps} SNPs, {ld_memory_mb:.1f} MB")

    # Apply LD shrinkage
    if config.shrink_corr < 1.0:
        print(f"Applying LD shrinkage: {config.shrink_corr:.2f}")
        ld.apply_shrinkage(config.shrink_corr)

    # Extract GWAS data
    beta_1 = gwas_df['beta_1'].to_numpy(dtype=np.float32)
    se_1 = gwas_df['se_1'].to_numpy(dtype=np.float32)
    beta_2 = gwas_df['beta_2'].to_numpy(dtype=np.float32)
    se_2 = gwas_df['se_2'].to_numpy(dtype=np.float32)
    af = gwas_df['af'].to_numpy(dtype=np.float32)
    S = np.sqrt(2 * af * (1 - af))
    S_reciprocal = (1.0 / S).astype(np.float32)
    S_squared = S ** 2
    log_var = 2 * np.log(S, dtype=np.float32)
    n_snps = len(gwas_df)
    n_chains = config.num_chains

    # Precompute R⁻¹z vectors for exact (λ₁, λ₂, ρ) updates
    z_1 = beta_1 / se_1
    z_2 = beta_2 / se_2
    print("\nPrecomputing R⁻¹z...")
    u1, u2 = _precompute_Rinv_z(ld, z_1, z_2)

    S_squared_sum = np.sum(S_squared)

    # Initialize state arrays for shared effects (γ_s)
    # λ₁ = 1 fixed for identifiability; σ²_s is estimated
    gamma_s_chains = np.zeros((n_chains, n_snps), dtype=np.float32)
    causal_s_chains = np.zeros((n_chains, n_snps), dtype=bool)

    h2_s_chains = np.full(n_chains, config.h2_init[0], dtype=np.float32)
    p_s_chains = np.clip(config.vec_p_init, *config.p_bounds).astype(np.float32)
    alpha_s_chains = np.full(n_chains, -0.5, dtype=np.float32)
    sigma2_s_chains = h2_s_chains / (p_s_chains * S_squared_sum)

    # Initialize state arrays for trait-1-independent effects (γ₁)
    gamma_1_chains = np.zeros((n_chains, n_snps), dtype=np.float32)
    causal_1_chains = np.zeros((n_chains, n_snps), dtype=bool)

    h2_1_chains = np.full(n_chains, config.h2_init[1], dtype=np.float32)
    p_1_chains = np.clip(config.vec_p_init, *config.p_bounds).astype(np.float32)
    alpha_1_chains = np.zeros(n_chains, dtype=np.float32)
    sigma2_1_chains = h2_1_chains / (p_1_chains * S_squared_sum)

    # Initialize state arrays for trait-2-independent effects (γ₂)
    gamma_2_chains = np.zeros((n_chains, n_snps), dtype=np.float32)
    causal_2_chains = np.zeros((n_chains, n_snps), dtype=bool)

    h2_2_chains = np.full(n_chains, config.h2_init[2], dtype=np.float32)
    p_2_chains = np.clip(config.vec_p_init, *config.p_bounds).astype(np.float32)
    alpha_2_chains = np.zeros(n_chains, dtype=np.float32)
    sigma2_2_chains = h2_2_chains / (p_2_chains * S_squared_sum)

    # Residuals and shared prediction tracking
    residuals_1 = np.tile(beta_1, (n_chains, 1)).astype(np.float32)
    residuals_2 = np.tile(beta_2, (n_chains, 1)).astype(np.float32)
    pred_s = np.zeros((n_chains, n_snps), dtype=np.float32)

    # Initialize cross-trait parameters (λ₁=1 fixed, only λ₂ estimated)
    lambda_chains = np.zeros(n_chains, dtype=np.float32)
    rho_chains = np.zeros(n_chains, dtype=np.float32)

    # Accumulators for shared
    sum_gamma_s = np.zeros((n_chains, n_snps), dtype=np.float32)
    sum_causal_s = np.zeros((n_chains, n_snps), dtype=np.int32)
    sum_p_s = np.zeros(n_chains, dtype=np.float32)
    sum_alpha_s = np.zeros(n_chains, dtype=np.float32)

    # Accumulators for trait-1-independent
    sum_gamma_1 = np.zeros((n_chains, n_snps), dtype=np.float32)
    sum_causal_1 = np.zeros((n_chains, n_snps), dtype=np.int32)
    sum_p_1 = np.zeros(n_chains, dtype=np.float32)
    sum_alpha_1 = np.zeros(n_chains, dtype=np.float32)

    # Accumulators for trait-2-independent
    sum_gamma_2 = np.zeros((n_chains, n_snps), dtype=np.float32)
    sum_causal_2 = np.zeros((n_chains, n_snps), dtype=np.int32)
    sum_p_2 = np.zeros(n_chains, dtype=np.float32)
    sum_alpha_2 = np.zeros(n_chains, dtype=np.float32)

    # Accumulators for h² (component and total)
    sum_h2_s = np.zeros(n_chains, dtype=np.float32)
    sum_h2_1_indep = np.zeros(n_chains, dtype=np.float32)
    sum_h2_2_indep = np.zeros(n_chains, dtype=np.float32)
    sum_h2_1 = np.zeros(n_chains, dtype=np.float32)
    sum_h2_2 = np.zeros(n_chains, dtype=np.float32)

    # Accumulators for cross-trait
    sum_lambda = np.zeros(n_chains, dtype=np.float32)
    sum_rho = np.zeros(n_chains, dtype=np.float32)

    # Accumulators for combined PGS: β_k = λ_k γ_s + γ_k
    sum_weights_1 = np.zeros((n_chains, n_snps), dtype=np.float32)
    sum_weights_2 = np.zeros((n_chains, n_snps), dtype=np.float32)

    total_iter = config.burn_in + config.num_iter

    # Set Numba threads
    if config.num_threads > 0:
        numba.set_num_threads(config.num_threads)

    actual_threads = numba.get_num_threads()
    print(f"\nRunning Gibbs sampler:")
    print(f"  Chains: {n_chains}")
    print(f"  Iterations: {config.burn_in} burn-in + {config.num_iter} sampling")
    print(f"  Parallelization: Numba with {actual_threads} threads")

    start_time = time.time()

    p_min, p_max = config.p_bounds
    alpha_min, alpha_max = config.alpha_bounds
    lambda_min, lambda_max = config.lambda_bounds
    rho_min, rho_max = config.rho_bounds

    # Master RNG: drives both the per-iteration Gibbs seeds and the
    # conditional-posterior draws, so config.seed makes a run reproducible.
    rng = np.random.default_rng(config.seed)
    hyper_rng = rng if config.sample_hyperparams else None

    for iteration in range(total_iter):
        # Phase 1: per-SNP gamma updates (numba, parallel over chain x block)
        seeds = rng.integers(0, 2**31, size=(n_chains, n_blocks), dtype=np.int64)
        _gibbs_update_gammas(
            gamma_s_chains, gamma_1_chains, gamma_2_chains,
            causal_s_chains, causal_1_chains, causal_2_chains,
            residuals_1, residuals_2, pred_s,
            alpha_s_chains, sigma2_s_chains, p_s_chains,
            alpha_1_chains, sigma2_1_chains, p_1_chains,
            alpha_2_chains, sigma2_2_chains, p_2_chains,
            lambda_chains, rho_chains,
            R, block_sizes, block_starts, window_starts, window_widths, row_idxs,
            se_1, se_2, S, S_reciprocal,
            seeds
        )

        # Phase 2: global parameter updates

        # Component h²: Σ S² γ²
        h2_s_new = np.sum(S_squared * gamma_s_chains ** 2, axis=1)
        h2_1_indep_new = np.sum(S_squared * gamma_1_chains ** 2, axis=1)
        h2_2_indep_new = np.sum(S_squared * gamma_2_chains ** 2, axis=1)

        # Total trait h²: h²₁ = Σ S²(γ_s + γ₁)², h²₂ = Σ S²(λ·γ_s + γ₂)²
        combined_1 = gamma_s_chains + gamma_1_chains  # λ₁ = 1
        combined_2 = lambda_chains[:, np.newaxis] * gamma_s_chains + gamma_2_chains
        h2_1_new = np.sum(S_squared * combined_1 ** 2, axis=1)
        h2_2_new = np.sum(S_squared * combined_2 ** 2, axis=1)
        h2_1_chains[:] = h2_1_new.astype(np.float32)
        h2_2_chains[:] = h2_2_new.astype(np.float32)

        # p for all three gamma vectors: posterior mean, or Beta(1+k, 1+(M−k)) draw
        n_causal_s = np.sum(causal_s_chains, axis=1)
        n_causal_1 = np.sum(causal_1_chains, axis=1)
        n_causal_2 = np.sum(causal_2_chains, axis=1)
        if hyper_rng is None:
            p_s_new = (n_causal_s + 1) / (n_snps + 2)
            p_1_new = (n_causal_1 + 1) / (n_snps + 2)
            p_2_new = (n_causal_2 + 1) / (n_snps + 2)
        else:
            p_s_new = hyper_rng.beta(1 + n_causal_s, 1 + (n_snps - n_causal_s))
            p_1_new = hyper_rng.beta(1 + n_causal_1, 1 + (n_snps - n_causal_1))
            p_2_new = hyper_rng.beta(1 + n_causal_2, 1 + (n_snps - n_causal_2))
        p_s_chains[:] = np.clip(p_s_new, p_min, p_max).astype(np.float32)
        p_1_chains[:] = np.clip(p_1_new, p_min, p_max).astype(np.float32)
        p_2_chains[:] = np.clip(p_2_new, p_min, p_max).astype(np.float32)

        # Per-chain optimizations (MLE point estimates, or Laplace/Beta draws)
        for c in range(n_chains):
            # (α, σ²) for all three gamma vectors
            alpha_s_chains[c], sigma2_s_chains[c] = _update_alpha_sigma2(
                gamma_s_chains[c], causal_s_chains[c],
                alpha_s_chains[c], sigma2_s_chains[c],
                log_var, alpha_min, alpha_max, hyper_rng
            )
            alpha_1_chains[c], sigma2_1_chains[c] = _update_alpha_sigma2(
                gamma_1_chains[c], causal_1_chains[c],
                alpha_1_chains[c], sigma2_1_chains[c],
                log_var, alpha_min, alpha_max, hyper_rng
            )
            alpha_2_chains[c], sigma2_2_chains[c] = _update_alpha_sigma2(
                gamma_2_chains[c], causal_2_chains[c],
                alpha_2_chains[c], sigma2_2_chains[c],
                log_var, alpha_min, alpha_max, hyper_rng
            )
            # (λ, ρ) joint update (λ₁=1 fixed)
            lam_new, rho_new = _update_lambda_rho(
                residuals_1[c], residuals_2[c], pred_s[c],
                gamma_s_chains[c], gamma_1_chains[c], gamma_2_chains[c],
                se_1, se_2, u1, u2,
                lambda_chains[c], rho_chains[c],
                lambda_min, lambda_max, rho_min, rho_max, n_snps,
                hyper_rng
            )
            lambda_chains[c] = lam_new
            rho_chains[c] = rho_new

        # Accumulate samples after burn-in
        if iteration >= config.burn_in:
            sum_gamma_s += gamma_s_chains
            sum_gamma_1 += gamma_1_chains
            sum_gamma_2 += gamma_2_chains
            sum_causal_s += causal_s_chains.astype(np.int32)
            sum_causal_1 += causal_1_chains.astype(np.int32)
            sum_causal_2 += causal_2_chains.astype(np.int32)
            sum_h2_s += h2_s_new
            sum_h2_1_indep += h2_1_indep_new
            sum_h2_2_indep += h2_2_indep_new
            sum_h2_1 += h2_1_chains
            sum_h2_2 += h2_2_chains
            sum_p_s += p_s_chains
            sum_p_1 += p_1_chains
            sum_p_2 += p_2_chains
            sum_alpha_s += alpha_s_chains
            sum_alpha_1 += alpha_1_chains
            sum_alpha_2 += alpha_2_chains
            sum_lambda += lambda_chains
            sum_rho += rho_chains
            sum_weights_1 += gamma_s_chains + gamma_1_chains  # λ₁ = 1
            sum_weights_2 += lambda_chains[:, np.newaxis] * gamma_s_chains + gamma_2_chains

    elapsed = time.time() - start_time
    print(f"\nCompleted in {elapsed:.2f}s ({elapsed/total_iter:.2f}s per iteration)")

    # Compute per-chain posterior means
    gamma_s_post_chains = sum_gamma_s / config.num_iter
    gamma_1_post_chains = sum_gamma_1 / config.num_iter
    gamma_2_post_chains = sum_gamma_2 / config.num_iter

    h2_s_samples = sum_h2_s / config.num_iter
    h2_1_indep_samples = sum_h2_1_indep / config.num_iter
    h2_2_indep_samples = sum_h2_2_indep / config.num_iter
    h2_1_samples = sum_h2_1 / config.num_iter
    h2_2_samples = sum_h2_2 / config.num_iter
    p_s_samples = sum_p_s / config.num_iter
    p_1_samples = sum_p_1 / config.num_iter
    p_2_samples = sum_p_2 / config.num_iter
    alpha_s_samples = sum_alpha_s / config.num_iter
    alpha_1_samples = sum_alpha_1 / config.num_iter
    alpha_2_samples = sum_alpha_2 / config.num_iter
    lambda_samples = sum_lambda / config.num_iter
    rho_samples = sum_rho / config.num_iter

    # Aggregate across chains: component posteriors
    weights_s = np.mean(gamma_s_post_chains, axis=0)
    weights_1_indep = np.mean(gamma_1_post_chains, axis=0)
    weights_2_indep = np.mean(gamma_2_post_chains, axis=0)

    # Combined PGS weights: E[λ_k γ_s + γ_k] (accumulated per-iteration)
    weights_1_chains = sum_weights_1 / config.num_iter
    weights_2_chains = sum_weights_2 / config.num_iter
    weights_1 = np.mean(weights_1_chains, axis=0)
    weights_2 = np.mean(weights_2_chains, axis=0)

    # Parameter estimates with CIs
    def make_est_dict(samples):
        return {
            'mean': float(np.mean(samples)),
            'median': float(np.median(samples)),
            'ci_lower': float(np.quantile(samples, 0.025)),
            'ci_upper': float(np.quantile(samples, 0.975))
        }

    h2_s_est = make_est_dict(h2_s_samples)
    h2_1_indep_est = make_est_dict(h2_1_indep_samples)
    h2_2_indep_est = make_est_dict(h2_2_indep_samples)
    h2_1_est = make_est_dict(h2_1_samples)
    h2_2_est = make_est_dict(h2_2_samples)
    p_s_est = make_est_dict(p_s_samples)
    p_1_est = make_est_dict(p_1_samples)
    p_2_est = make_est_dict(p_2_samples)
    alpha_s_est = make_est_dict(alpha_s_samples)
    alpha_1_est = make_est_dict(alpha_1_samples)
    alpha_2_est = make_est_dict(alpha_2_samples)
    lambda_est = make_est_dict(lambda_samples)
    rho_est = make_est_dict(rho_samples)

    # Compute PGS variances
    print("\nComputing PGS variances...")
    pgs_1_var = compute_pgs_var(weights_1, gwas_df, ld)
    pgs_2_var = compute_pgs_var(weights_2, gwas_df, ld)

    # Print results
    print("\n" + "="*60)
    print("Bpred Two-Trait (3-gamma) Results:")
    print("="*60)
    print("\nComponent parameters:")
    print("  Shared (γ_s):")
    print(f"    h² = {h2_s_est['mean']:.4f} [{h2_s_est['ci_lower']:.4f}, {h2_s_est['ci_upper']:.4f}]")
    print(f"    p  = {p_s_est['mean']:.4f} [{p_s_est['ci_lower']:.4f}, {p_s_est['ci_upper']:.4f}]")
    print(f"    α  = {alpha_s_est['mean']:.4f} [{alpha_s_est['ci_lower']:.4f}, {alpha_s_est['ci_upper']:.4f}]")
    print("  Trait 1 independent (γ₁):")
    print(f"    h² = {h2_1_indep_est['mean']:.4f} [{h2_1_indep_est['ci_lower']:.4f}, {h2_1_indep_est['ci_upper']:.4f}]")
    print(f"    p  = {p_1_est['mean']:.4f} [{p_1_est['ci_lower']:.4f}, {p_1_est['ci_upper']:.4f}]")
    print(f"    α  = {alpha_1_est['mean']:.4f} [{alpha_1_est['ci_lower']:.4f}, {alpha_1_est['ci_upper']:.4f}]")
    print("  Trait 2 independent (γ₂):")
    print(f"    h² = {h2_2_indep_est['mean']:.4f} [{h2_2_indep_est['ci_lower']:.4f}, {h2_2_indep_est['ci_upper']:.4f}]")
    print(f"    p  = {p_2_est['mean']:.4f} [{p_2_est['ci_lower']:.4f}, {p_2_est['ci_upper']:.4f}]")
    print(f"    α  = {alpha_2_est['mean']:.4f} [{alpha_2_est['ci_lower']:.4f}, {alpha_2_est['ci_upper']:.4f}]")

    print("\nCross-trait:")
    print(f"  λ  = {lambda_est['mean']:.4f} [{lambda_est['ci_lower']:.4f}, {lambda_est['ci_upper']:.4f}]")
    print(f"  ρ  = {rho_est['mean']:.4f} [{rho_est['ci_lower']:.4f}, {rho_est['ci_upper']:.4f}]")

    print("\nTrait totals:")
    print(f"  Trait 1: h² = {h2_1_est['mean']:.4f} [{h2_1_est['ci_lower']:.4f}, {h2_1_est['ci_upper']:.4f}], PGS var = {pgs_1_var:.4f}")
    print(f"  Trait 2: h² = {h2_2_est['mean']:.4f} [{h2_2_est['ci_lower']:.4f}, {h2_2_est['ci_upper']:.4f}], PGS var = {pgs_2_var:.4f}")
    print("="*60)

    return {
        # Combined PGS weights (for PGS construction)
        'weights_1': weights_1,
        'weights_2': weights_2,

        # Component posteriors
        'weights_s': weights_s,
        'weights_1_indep': weights_1_indep,
        'weights_2_indep': weights_2_indep,

        # Component parameter estimates
        'h2_s_est': h2_s_est,
        'p_s_est': p_s_est,
        'alpha_s_est': alpha_s_est,
        'h2_1_indep_est': h2_1_indep_est,
        'p_1_est': p_1_est,
        'alpha_1_est': alpha_1_est,
        'h2_2_indep_est': h2_2_indep_est,
        'p_2_est': p_2_est,
        'alpha_2_est': alpha_2_est,

        # Trait-level estimates (h² = Σ S²(λ_k γ_s + γ_k)²)
        'h2_1_est': h2_1_est,
        'h2_2_est': h2_2_est,

        # Cross-trait parameter estimates
        'lambda_est': lambda_est,
        'rho_est': rho_est,

        # PGS variances
        'pgs_1_var': pgs_1_var,
        'pgs_2_var': pgs_2_var,

        # Per-chain results
        'gamma_s_post_chains': gamma_s_post_chains,
        'gamma_1_post_chains': gamma_1_post_chains,
        'gamma_2_post_chains': gamma_2_post_chains,
        'h2_s_samples': h2_s_samples,
        'h2_1_indep_samples': h2_1_indep_samples,
        'h2_2_indep_samples': h2_2_indep_samples,
        'h2_1_samples': h2_1_samples,
        'h2_2_samples': h2_2_samples,
        'p_s_samples': p_s_samples,
        'p_1_samples': p_1_samples,
        'p_2_samples': p_2_samples,
        'alpha_s_samples': alpha_s_samples,
        'alpha_1_samples': alpha_1_samples,
        'alpha_2_samples': alpha_2_samples,
        'lambda_samples': lambda_samples,
        'rho_samples': rho_samples,

        # QC-filtered data
        'gwas_df': gwas_df,
    }
