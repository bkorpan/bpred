"""
Bpred Two-Trait: Bayesian PGS training with directed cross-trait effects

This module implements a two-trait extension of the Bpred algorithm where
trait 1 affects trait 2 (but not vice-versa):

Cross-trait effect matrix: [[1, 0], [λ, 1]]
- Trait 1 observed: β₁ = γ₁
- Trait 2 observed: β₂ = λ·γ₁ + γ₂

Each trait has separate:
- h² (SNP heritability)
- p (polygenicity)
- α (MAF-dependent effect size scaling)
- σ²_β (effect size variance)
- causal indicators

Cross-trait parameters:
- λ (cross-trait effect: how much trait 1 effects affect trait 2)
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
class BpredDirectedConfig:
    """Configuration for two-trait Bpred algorithm (directed model)"""
    # Sampling parameters
    burn_in: int = 500
    num_iter: int = 500

    # Chain parameters
    num_chains: int = 30
    vec_p_init: Optional[np.ndarray] = None
    h2_init: Optional[List[float]] = None  # [h2_trait1, h2_trait2]
    num_threads: int = -1
    seed: Optional[int] = None  # RNG seed for reproducible runs (None = nondeterministic)

    # Robustness parameters
    shrink_corr: float = 1.0

    # Parameter bounds (per-trait)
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
            self.h2_init = [0.1, 0.1]


# ============================================================================
# Numba Helper Functions
# ============================================================================

@numba.njit(fastmath=True)
def _compute_log_bayes_factors(
        r1, r2, var_lik_1, var_lik_2, cov_lik,
        var_prior_1, var_prior_2, lam
):
    """
    Compute log Bayes factors for 4 causal configurations relative to (0,0).

    Returns: (log_bf_00, log_bf_10, log_bf_01, log_bf_11)
    """
    # Likelihood precision matrix
    det_lik = var_lik_1 * var_lik_2 - cov_lik * cov_lik
    if det_lik < 1e-20:
        det_lik = np.float32(1e-20)

    inv_scale = np.float32(1.0) / det_lik
    prec_11 = var_lik_2 * inv_scale
    prec_22 = var_lik_1 * inv_scale
    prec_12 = -cov_lik * inv_scale

    # (0,0): Null - quadratic form at (0, 0)
    quad_null = prec_11 * r1 * r1 + 2 * prec_12 * r1 * r2 + prec_22 * r2 * r2
    log_bf_00 = np.float32(0.0)

    # (1,0): Only γ₁ causal, signal = (γ₁, λ·γ₁)
    v1, v2 = np.float32(1.0), lam
    cov_marg_11_10 = var_lik_1 + var_prior_1 * v1 * v1
    cov_marg_22_10 = var_lik_2 + var_prior_1 * v2 * v2
    cov_marg_12_10 = cov_lik + var_prior_1 * v1 * v2

    det_marg_10 = cov_marg_11_10 * cov_marg_22_10 - cov_marg_12_10 * cov_marg_12_10
    if det_marg_10 < 1e-20:
        det_marg_10 = np.float32(1e-20)

    inv_scale_10 = np.float32(1.0) / det_marg_10
    prec_marg_11_10 = cov_marg_22_10 * inv_scale_10
    prec_marg_22_10 = cov_marg_11_10 * inv_scale_10
    prec_marg_12_10 = -cov_marg_12_10 * inv_scale_10

    quad_10 = prec_marg_11_10 * r1 * r1 + 2 * prec_marg_12_10 * r1 * r2 + prec_marg_22_10 * r2 * r2
    log_bf_10 = np.float32(0.5) * (np.log(det_lik) - np.log(det_marg_10) + quad_null - quad_10)

    # (0,1): Only γ₂ causal, signal = (0, γ₂)
    cov_marg_11_01 = var_lik_1
    cov_marg_22_01 = var_lik_2 + var_prior_2
    cov_marg_12_01 = cov_lik

    det_marg_01 = cov_marg_11_01 * cov_marg_22_01 - cov_marg_12_01 * cov_marg_12_01
    if det_marg_01 < 1e-20:
        det_marg_01 = np.float32(1e-20)

    inv_scale_01 = np.float32(1.0) / det_marg_01
    prec_marg_11_01 = cov_marg_22_01 * inv_scale_01
    prec_marg_22_01 = cov_marg_11_01 * inv_scale_01
    prec_marg_12_01 = -cov_marg_12_01 * inv_scale_01

    quad_01 = prec_marg_11_01 * r1 * r1 + 2 * prec_marg_12_01 * r1 * r2 + prec_marg_22_01 * r2 * r2
    log_bf_01 = np.float32(0.5) * (np.log(det_lik) - np.log(det_marg_01) + quad_null - quad_01)

    # (1,1): Both causal, signal = (γ₁, λ·γ₁ + γ₂)
    # A·diag(τ₁², τ₂²)·A' where A = [[1, 0], [λ, 1]]
    prior_cov_11 = var_prior_1
    prior_cov_22 = lam * lam * var_prior_1 + var_prior_2
    prior_cov_12 = lam * var_prior_1

    cov_marg_11_11 = var_lik_1 + prior_cov_11
    cov_marg_22_11 = var_lik_2 + prior_cov_22
    cov_marg_12_11 = cov_lik + prior_cov_12

    det_marg_11 = cov_marg_11_11 * cov_marg_22_11 - cov_marg_12_11 * cov_marg_12_11
    if det_marg_11 < 1e-20:
        det_marg_11 = np.float32(1e-20)

    inv_scale_11 = np.float32(1.0) / det_marg_11
    prec_marg_11_11 = cov_marg_22_11 * inv_scale_11
    prec_marg_22_11 = cov_marg_11_11 * inv_scale_11
    prec_marg_12_11 = -cov_marg_12_11 * inv_scale_11

    quad_11 = prec_marg_11_11 * r1 * r1 + 2 * prec_marg_12_11 * r1 * r2 + prec_marg_22_11 * r2 * r2
    log_bf_11 = np.float32(0.5) * (np.log(det_lik) - np.log(det_marg_11) + quad_null - quad_11)

    return log_bf_00, log_bf_10, log_bf_01, log_bf_11


@numba.njit(fastmath=True)
def _sample_configuration(log_bf_00, log_bf_10, log_bf_01, log_bf_11,
                          p1, p2, uniform_sample):
    """Sample causal configuration from posterior. Returns 0-3."""
    log_prior_00 = np.log((1 - p1) * (1 - p2))
    log_prior_10 = np.log(p1 * (1 - p2))
    log_prior_01 = np.log((1 - p1) * p2)
    log_prior_11 = np.log(p1 * p2)

    log_post_00 = log_prior_00 + log_bf_00
    log_post_10 = log_prior_10 + log_bf_10
    log_post_01 = log_prior_01 + log_bf_01
    log_post_11 = log_prior_11 + log_bf_11

    max_log = max(log_post_00, max(log_post_10, max(log_post_01, log_post_11)))

    exp_00 = np.exp(log_post_00 - max_log)
    exp_10 = np.exp(log_post_10 - max_log)
    exp_01 = np.exp(log_post_01 - max_log)
    exp_11 = np.exp(log_post_11 - max_log)

    total = exp_00 + exp_10 + exp_01 + exp_11

    cum_00 = exp_00 / total
    cum_10 = cum_00 + exp_10 / total
    cum_01 = cum_10 + exp_01 / total

    if uniform_sample < cum_00:
        return 0
    elif uniform_sample < cum_10:
        return 1
    elif uniform_sample < cum_01:
        return 2
    else:
        return 3


@numba.njit(fastmath=True)
def _sample_effects_config_10(r1, r2, var_lik_1, var_lik_2, cov_lik,
                               var_prior_1, lam, normal_sample):
    """Sample γ₁ for config (1,0): only trait 1 causal."""
    det_lik = var_lik_1 * var_lik_2 - cov_lik * cov_lik
    if det_lik < 1e-20:
        det_lik = np.float32(1e-20)

    inv_scale = np.float32(1.0) / det_lik
    prec_11 = var_lik_2 * inv_scale
    prec_22 = var_lik_1 * inv_scale
    prec_12 = -cov_lik * inv_scale

    v1, v2 = np.float32(1.0), lam

    # v' Σ⁻¹ v
    vSinv_v = v1 * (prec_11 * v1 + prec_12 * v2) + v2 * (prec_12 * v1 + prec_22 * v2)

    # v' Σ⁻¹ r
    vSinv_r = v1 * (prec_11 * r1 + prec_12 * r2) + v2 * (prec_12 * r1 + prec_22 * r2)

    post_prec = vSinv_v + np.float32(1.0) / var_prior_1
    post_var = np.float32(1.0) / post_prec
    post_mean = post_var * vSinv_r

    g1 = post_mean + normal_sample * np.sqrt(post_var)
    return g1, np.float32(0.0)


@numba.njit(fastmath=True)
def _sample_effects_config_01(r1, r2, var_lik_1, var_lik_2, cov_lik,
                               var_prior_2, normal_sample):
    """Sample γ₂ for config (0,1): only trait 2 causal."""
    det_lik = var_lik_1 * var_lik_2 - cov_lik * cov_lik
    if det_lik < 1e-20:
        det_lik = np.float32(1e-20)

    inv_scale = np.float32(1.0) / det_lik
    prec_22 = var_lik_1 * inv_scale
    prec_12 = -cov_lik * inv_scale

    vSinv_v = prec_22
    vSinv_r = prec_12 * r1 + prec_22 * r2

    post_prec = vSinv_v + np.float32(1.0) / var_prior_2
    post_var = np.float32(1.0) / post_prec
    post_mean = post_var * vSinv_r

    g2 = post_mean + normal_sample * np.sqrt(post_var)
    return np.float32(0.0), g2


@numba.njit(fastmath=True)
def _sample_effects_config_11(r1, r2, var_lik_1, var_lik_2, cov_lik,
                               var_prior_1, var_prior_2, lam,
                               normal_sample_1, normal_sample_2):
    """Sample (γ₁, γ₂) jointly for config (1,1): both causal."""
    det_lik = var_lik_1 * var_lik_2 - cov_lik * cov_lik
    if det_lik < 1e-20:
        det_lik = np.float32(1e-20)

    inv_scale = np.float32(1.0) / det_lik
    Sinv_11 = var_lik_2 * inv_scale
    Sinv_22 = var_lik_1 * inv_scale
    Sinv_12 = -cov_lik * inv_scale

    # A' Σ⁻¹ A where A = [[1, 0], [λ, 1]]
    SA_11 = Sinv_11 + lam * Sinv_12
    SA_12 = Sinv_12
    SA_21 = Sinv_12 + lam * Sinv_22
    SA_22 = Sinv_22

    ATSA_11 = SA_11 + lam * SA_21
    ATSA_12 = SA_12 + lam * SA_22
    ATSA_21 = SA_21
    ATSA_22 = SA_22

    prior_prec_1 = np.float32(1.0) / var_prior_1
    prior_prec_2 = np.float32(1.0) / var_prior_2

    post_prec_11 = ATSA_11 + prior_prec_1
    post_prec_22 = ATSA_22 + prior_prec_2
    post_prec_12 = ATSA_12
    post_prec_21 = ATSA_21

    det_post_prec = post_prec_11 * post_prec_22 - post_prec_12 * post_prec_21
    if det_post_prec < 1e-20:
        det_post_prec = np.float32(1e-20)

    inv_det = np.float32(1.0) / det_post_prec
    post_cov_11 = post_prec_22 * inv_det
    post_cov_22 = post_prec_11 * inv_det
    post_cov_12 = -post_prec_12 * inv_det

    Sinv_r_1 = Sinv_11 * r1 + Sinv_12 * r2
    Sinv_r_2 = Sinv_12 * r1 + Sinv_22 * r2

    AT_Sinv_r_1 = Sinv_r_1 + lam * Sinv_r_2
    AT_Sinv_r_2 = Sinv_r_2

    post_mean_1 = post_cov_11 * AT_Sinv_r_1 + post_cov_12 * AT_Sinv_r_2
    post_mean_2 = post_cov_12 * AT_Sinv_r_1 + post_cov_22 * AT_Sinv_r_2

    # Cholesky for bivariate sampling
    L_11 = np.sqrt(post_cov_11)
    L_21 = post_cov_12 / L_11 if L_11 > 1e-10 else np.float32(0.0)
    L_22_sq = post_cov_22 - L_21 * L_21
    L_22 = np.sqrt(max(L_22_sq, np.float32(1e-20)))

    g1 = post_mean_1 + L_11 * normal_sample_1
    g2 = post_mean_2 + L_21 * normal_sample_1 + L_22 * normal_sample_2

    return g1, g2


# ============================================================================
# Numba kernel for per-SNP Gibbs updates (directed two-trait)
# ============================================================================

@numba.njit(parallel=True, fastmath=True)
def _gibbs_update_gammas(
        # Mutable state
        gamma_1_chains, gamma_2_chains,
        causal_1_chains, causal_2_chains,
        residuals_1, residuals_2,
        # Per-chain parameters (read-only)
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
    n_chains = gamma_1_chains.shape[0]
    n_blocks = block_sizes.shape[0]

    for t in numba.prange(n_chains * n_blocks):
        c = t // n_blocks
        b = t % n_blocks
        m = block_sizes[b]
        block_start = block_starts[b]

        lam = lambda_chains[c]
        rho = rho_chains[c]
        a1 = alpha_1_chains[c]; s2_1 = sigma2_1_chains[c]; p1 = p_1_chains[c]
        a2 = alpha_2_chains[c]; s2_2 = sigma2_2_chains[c]; p2 = p_2_chains[c]

        np.random.seed(seeds[c, b])
        uniform_samples = np.random.rand(m).astype(np.float32)
        normal_samples_1 = np.random.randn(m).astype(np.float32)
        normal_samples_2 = np.random.randn(m).astype(np.float32)

        for r in range(m):
            i = block_start + r

            g1_old = gamma_1_chains[c, i]
            g2_old = gamma_2_chains[c, i]

            # Restore data residuals (add back current effects)
            r1 = residuals_1[c, i] + g1_old
            r2 = residuals_2[c, i] + g2_old + lam * g1_old

            # Likelihood variances
            var_lik_1 = se_1[i] * se_1[i]
            var_lik_2 = se_2[i] * se_2[i]
            cov_lik = rho * se_1[i] * se_2[i]

            S_i = S[i]
            vp1 = s2_1 * S_i ** (2 * a1)
            vp2 = s2_2 * S_i ** (2 * a2)

            # Compute log Bayes factors for 4 configurations
            log_bf_00, log_bf_10, log_bf_01, log_bf_11 = _compute_log_bayes_factors(
                r1, r2, var_lik_1, var_lik_2, cov_lik, vp1, vp2, lam
            )

            # Sample configuration
            config = _sample_configuration(
                log_bf_00, log_bf_10, log_bf_01, log_bf_11,
                p1, p2, uniform_samples[r]
            )

            # Sample effects based on configuration
            if config == 0:  # (0, 0)
                g1_new, g2_new = np.float32(0.0), np.float32(0.0)
                is_causal_1, is_causal_2 = False, False
            elif config == 1:  # (1, 0)
                g1_new, g2_new = _sample_effects_config_10(
                    r1, r2, var_lik_1, var_lik_2, cov_lik,
                    vp1, lam, normal_samples_1[r]
                )
                is_causal_1, is_causal_2 = True, False
            elif config == 2:  # (0, 1)
                g1_new, g2_new = _sample_effects_config_01(
                    r1, r2, var_lik_1, var_lik_2, cov_lik,
                    vp2, normal_samples_1[r]
                )
                is_causal_1, is_causal_2 = False, True
            else:  # (1, 1)
                g1_new, g2_new = _sample_effects_config_11(
                    r1, r2, var_lik_1, var_lik_2, cov_lik,
                    vp1, vp2, lam,
                    normal_samples_1[r], normal_samples_2[r]
                )
                is_causal_1, is_causal_2 = True, True

            # Update state
            gamma_1_chains[c, i] = g1_new
            gamma_2_chains[c, i] = g2_new
            causal_1_chains[c, i] = is_causal_1
            causal_2_chains[c, i] = is_causal_2

            # Update residuals for the LD block
            delta_1 = g1_new - g1_old
            delta_2 = g2_new - g2_old

            if delta_1 != 0.0 or delta_2 != 0.0:
                ws = window_starts[i]
                ww = window_widths[i]
                rp = row_idxs[i]
                ld_S = R_ld[rp:rp + ww] * (S_i * S_reciprocal[ws:ws + ww])
                # trait 1 residuals (affected by gamma_1); trait 2 (by gamma_2 + lambda*gamma_1)
                residuals_1[c, ws:ws + ww] -= ld_S * delta_1
                residuals_2[c, ws:ws + ww] -= ld_S * (delta_2 + lam * delta_1)


# ============================================================================
# Parameter update functions (scipy-based)
# ============================================================================

SufficientStats = namedtuple('SufficientStats', 'A B0 C E F0 G')


def _compute_sufficient_stats(residuals_1_c, residuals_2_c, pred_1_c,
                               gamma_1_c, gamma_2_c,
                               se_1, se_2, u1, u2,
                               lambda_current):
    """
    Compute 6 sufficient statistics for the (λ, ρ) likelihood.

    Vectors in z-space:
      a = residuals₁/se₁              (trait 1 z-residual, λ-independent)
      b = (residuals₂ + λ_curr·pred₁)/se₂  (trait 2 z-residual at λ=0)
      c = pred₁/se₂                   (λ design direction)

    Under constant N:  R⁻¹a = u₁ - γ₁/se₁,  R⁻¹b = u₂ - γ₂/se₂,  R⁻¹c = γ₁/se₂
    """
    a = residuals_1_c / se_1
    b = (residuals_2_c + lambda_current * pred_1_c) / se_2
    c = pred_1_c / se_2

    Rinv_a = u1 - gamma_1_c / se_1
    Rinv_b = u2 - gamma_2_c / se_2
    Rinv_c = gamma_1_c / se_2

    return SufficientStats(
        A=float(a @ Rinv_a),
        B0=float(b @ Rinv_b),
        C=float(c @ Rinv_c),
        E=float(b @ Rinv_c),
        F0=float(a @ Rinv_b),
        G=float(a @ Rinv_c),
    )


def _lambda_rho_neg_ll(theta, A, B0, C, E, F0, G, n_f):
    """
    Negative log-likelihood and gradient for (λ, ρ) in the directed model.

    ℓ = -n/2·log(1-ρ²) - (P₁ + P₂ - 2ρP₁₂) / (2(1-ρ²))

    where:
      P₁ = A                                (constant in λ)
      P₂ = B₀ - 2λE + λ²C                  (trait 2 quadratic in λ)
      P₁₂ = F₀ - λG                         (cross-trait, linear in λ)
    """
    lam, rho = theta
    rho2 = rho * rho
    omr2 = 1.0 - rho2

    P1 = A
    P2 = B0 - 2*lam*E + lam*lam*C
    P12 = F0 - lam*G
    Q = P1 + P2 - 2*rho*P12

    neg_ll = 0.5 * n_f * np.log(omr2) + Q / (2*omr2)

    # ∂Q/∂λ = -2E + 2λC + 2ρG
    dQ_dlam = -2*E + 2*lam*C + 2*rho*G
    g_lam = dQ_dlam / (2*omr2)

    g_rho = -n_f*rho/omr2 + (rho*(P1+P2) - P12*(1+rho2)) / (omr2*omr2)

    return neg_ll, np.array([g_lam, g_rho])


def _lambda_rho_hessian(theta, A, B0, C, E, F0, G, n_f):
    """Hessian of the (λ, ρ) negative log-likelihood (directed model)."""
    lam, rho = theta
    om = 1.0 - rho * rho
    P2 = B0 - 2*lam*E + lam*lam*C
    P12 = F0 - lam*G
    Q = A + P2 - 2*rho*P12
    P12p = -G                                  # dP12/dλ
    Ql = -2*E + 2*lam*C + 2*rho*G              # dQ/dλ
    H_ll = C / om
    H_lr = -P12p/om + rho*Ql/(om*om)
    H_rr = (-n_f*(1+rho*rho) + Q - 4*rho*P12)/(om*om) + 4*rho*rho*Q/(om**3)
    return np.array([[H_ll, H_lr], [H_lr, H_rr]])


def _update_lambda_rho(residuals_1_c, residuals_2_c, pred_1_c,
                        gamma_1_c, gamma_2_c,
                        se_1, se_2, u1, u2,
                        lambda_current, rho_current,
                        lambda_min, lambda_max, rho_min, rho_max, n_snps,
                        rng=None):
    """
    Joint update for (λ, ρ): scipy L-BFGS-B MLE, or a Laplace draw from the
    conditional posterior N(MLE, H⁻¹) when an rng is supplied.

    Modifies residuals_2_c in place for lambda changes.
    Returns (lambda_new, rho_new).
    """
    ss = _compute_sufficient_stats(
        residuals_1_c, residuals_2_c, pred_1_c,
        gamma_1_c, gamma_2_c,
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

    # Update residuals for lambda change
    delta_lambda = np.float32(lam) - lambda_current
    if delta_lambda != 0.0:
        residuals_2_c -= delta_lambda * pred_1_c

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
def bpred_directed(gwas_df: pd.DataFrame,
                    config: Optional[BpredDirectedConfig] = None) -> Dict:
    """
    Run two-trait Bpred algorithm with directed cross-trait effects.

    Parameters:
    -----------
    gwas_df : DataFrame with two-trait GWAS summary statistics
              Must have columns: ['ldref_id', 'chr', 'pos_hg19', 'beta_1', 'se_1',
                                  'beta_2', 'se_2', 'af', 'N_eff']
    config : BpredDirectedConfig (optional)

    Returns:
    --------
    dict containing results for both traits and cross-trait parameters
    """
    if config is None:
        config = BpredDirectedConfig()

    print(f"Running Bpred Two-Trait (directed) with {config.num_chains} chains")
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

    # Precompute R⁻¹z vectors for exact (λ, ρ) updates
    z_1 = beta_1 / se_1
    z_2 = beta_2 / se_2
    print("\nPrecomputing R⁻¹z...")
    u1, u2 = _precompute_Rinv_z(ld, z_1, z_2)

    S_squared_sum = np.sum(S_squared)

    # Initialize state arrays for trait 1
    gamma_1_chains = np.zeros((n_chains, n_snps), dtype=np.float32)
    causal_1_chains = np.zeros((n_chains, n_snps), dtype=bool)

    h2_1_chains = np.full(n_chains, config.h2_init[0], dtype=np.float32)
    p_1_chains = np.clip(config.vec_p_init, *config.p_bounds).astype(np.float32)
    alpha_1_chains = np.zeros(n_chains, dtype=np.float32)
    sigma2_1_chains = h2_1_chains / (p_1_chains * S_squared_sum)

    # Initialize state arrays for trait 2
    gamma_2_chains = np.zeros((n_chains, n_snps), dtype=np.float32)
    causal_2_chains = np.zeros((n_chains, n_snps), dtype=bool)

    h2_2_chains = np.full(n_chains, config.h2_init[1], dtype=np.float32)
    p_2_chains = np.clip(config.vec_p_init, *config.p_bounds).astype(np.float32)
    alpha_2_chains = np.zeros(n_chains, dtype=np.float32)
    sigma2_2_chains = h2_2_chains / (p_2_chains * S_squared_sum)

    # Residuals and trait-1 prediction tracking
    residuals_1 = np.tile(beta_1, (n_chains, 1)).astype(np.float32)
    residuals_2 = np.tile(beta_2, (n_chains, 1)).astype(np.float32)
    pred_1 = np.zeros((n_chains, n_snps), dtype=np.float32)

    # Initialize cross-trait parameters
    lambda_chains = np.zeros(n_chains, dtype=np.float32)
    rho_chains = np.zeros(n_chains, dtype=np.float32)

    # Accumulators
    sum_gamma_1 = np.zeros((n_chains, n_snps), dtype=np.float32)
    sum_causal_1 = np.zeros((n_chains, n_snps), dtype=np.int32)
    sum_h2_1 = np.zeros(n_chains, dtype=np.float32)
    sum_p_1 = np.zeros(n_chains, dtype=np.float32)
    sum_alpha_1 = np.zeros(n_chains, dtype=np.float32)

    sum_gamma_2 = np.zeros((n_chains, n_snps), dtype=np.float32)
    sum_causal_2 = np.zeros((n_chains, n_snps), dtype=np.int32)
    sum_h2_2 = np.zeros(n_chains, dtype=np.float32)
    sum_p_2 = np.zeros(n_chains, dtype=np.float32)
    sum_alpha_2 = np.zeros(n_chains, dtype=np.float32)

    sum_lambda = np.zeros(n_chains, dtype=np.float32)
    sum_rho = np.zeros(n_chains, dtype=np.float32)

    # Accumulators for combined PGS: β₂_post = λγ₁ + γ₂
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
            gamma_1_chains, gamma_2_chains,
            causal_1_chains, causal_2_chains,
            residuals_1, residuals_2,
            alpha_1_chains, sigma2_1_chains, p_1_chains,
            alpha_2_chains, sigma2_2_chains, p_2_chains,
            lambda_chains, rho_chains,
            R, block_sizes, block_starts, window_starts, window_widths, row_idxs,
            se_1, se_2, S, S_reciprocal,
            seeds
        )

        # Phase 2: global parameter updates

        # Compute pred_1 = beta_1 - residuals_1 for each chain
        pred_1[:] = beta_1 - residuals_1

        # h² for both traits (vectorized over chains)
        h2_1_new = np.sum(S_squared * gamma_1_chains ** 2, axis=1)
        h2_2_new = np.sum(S_squared * gamma_2_chains ** 2, axis=1)
        h2_1_chains[:] = h2_1_new.astype(np.float32)
        h2_2_chains[:] = h2_2_new.astype(np.float32)

        # p for both traits: posterior mean, or Beta(1+k, 1+(M−k)) draw
        n_causal_1 = np.sum(causal_1_chains, axis=1)
        n_causal_2 = np.sum(causal_2_chains, axis=1)
        if hyper_rng is None:
            p_1_new = (n_causal_1 + 1) / (n_snps + 2)
            p_2_new = (n_causal_2 + 1) / (n_snps + 2)
        else:
            p_1_new = hyper_rng.beta(1 + n_causal_1, 1 + (n_snps - n_causal_1))
            p_2_new = hyper_rng.beta(1 + n_causal_2, 1 + (n_snps - n_causal_2))
        p_1_chains[:] = np.clip(p_1_new, p_min, p_max).astype(np.float32)
        p_2_chains[:] = np.clip(p_2_new, p_min, p_max).astype(np.float32)

        # Per-chain optimizations (MLE point estimates, or Laplace/Beta draws)
        for c in range(n_chains):
            # (α, σ²) for both traits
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
            # (λ, ρ) joint update
            lam_new, rho_new = _update_lambda_rho(
                residuals_1[c], residuals_2[c], pred_1[c],
                gamma_1_chains[c], gamma_2_chains[c],
                se_1, se_2, u1, u2,
                lambda_chains[c], rho_chains[c],
                lambda_min, lambda_max, rho_min, rho_max, n_snps,
                hyper_rng
            )
            lambda_chains[c] = lam_new
            rho_chains[c] = rho_new

        # Accumulate samples after burn-in
        if iteration >= config.burn_in:
            sum_gamma_1 += gamma_1_chains
            sum_gamma_2 += gamma_2_chains
            sum_causal_1 += causal_1_chains.astype(np.int32)
            sum_causal_2 += causal_2_chains.astype(np.int32)
            sum_h2_1 += h2_1_chains
            sum_h2_2 += h2_2_chains
            sum_p_1 += p_1_chains
            sum_p_2 += p_2_chains
            sum_alpha_1 += alpha_1_chains
            sum_alpha_2 += alpha_2_chains
            sum_lambda += lambda_chains
            sum_rho += rho_chains
            sum_weights_2 += lambda_chains[:, np.newaxis] * gamma_1_chains + gamma_2_chains

    elapsed = time.time() - start_time
    print(f"\nCompleted in {elapsed:.2f}s ({elapsed/total_iter:.2f}s per iteration)")

    # Compute per-chain posterior means
    gamma_1_post_chains = sum_gamma_1 / config.num_iter
    gamma_2_post_chains = sum_gamma_2 / config.num_iter

    h2_1_samples = sum_h2_1 / config.num_iter
    h2_2_samples = sum_h2_2 / config.num_iter
    p_1_samples = sum_p_1 / config.num_iter
    p_2_samples = sum_p_2 / config.num_iter
    alpha_1_samples = sum_alpha_1 / config.num_iter
    alpha_2_samples = sum_alpha_2 / config.num_iter
    lambda_samples = sum_lambda / config.num_iter
    rho_samples = sum_rho / config.num_iter

    # Aggregate across chains
    weights_1 = np.mean(gamma_1_post_chains, axis=0)

    # Combined PGS for trait 2: E[λγ₁ + γ₂] (accumulated per-iteration)
    weights_2_chains = sum_weights_2 / config.num_iter
    weights_2 = np.mean(weights_2_chains, axis=0)

    # Parameter estimates with CIs
    def make_est_dict(samples):
        return {
            'mean': float(np.mean(samples)),
            'median': float(np.median(samples)),
            'ci_lower': float(np.quantile(samples, 0.025)),
            'ci_upper': float(np.quantile(samples, 0.975))
        }

    h2_1_est = make_est_dict(h2_1_samples)
    h2_2_est = make_est_dict(h2_2_samples)
    p_1_est = make_est_dict(p_1_samples)
    p_2_est = make_est_dict(p_2_samples)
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
    print("Bpred Two-Trait (directed) Results:")
    print("="*60)
    print("\nTrait 1:")
    print(f"  h² = {h2_1_est['mean']:.4f} [{h2_1_est['ci_lower']:.4f}, {h2_1_est['ci_upper']:.4f}]")
    print(f"  p  = {p_1_est['mean']:.4f} [{p_1_est['ci_lower']:.4f}, {p_1_est['ci_upper']:.4f}]")
    print(f"  α  = {alpha_1_est['mean']:.4f} [{alpha_1_est['ci_lower']:.4f}, {alpha_1_est['ci_upper']:.4f}]")
    print(f"  PGS variance = {pgs_1_var:.4f}")

    print("\nTrait 2:")
    print(f"  h² = {h2_2_est['mean']:.4f} [{h2_2_est['ci_lower']:.4f}, {h2_2_est['ci_upper']:.4f}]")
    print(f"  p  = {p_2_est['mean']:.4f} [{p_2_est['ci_lower']:.4f}, {p_2_est['ci_upper']:.4f}]")
    print(f"  α  = {alpha_2_est['mean']:.4f} [{alpha_2_est['ci_lower']:.4f}, {alpha_2_est['ci_upper']:.4f}]")
    print(f"  PGS variance = {pgs_2_var:.4f}")

    print("\nCross-trait:")
    print(f"  λ  = {lambda_est['mean']:.4f} [{lambda_est['ci_lower']:.4f}, {lambda_est['ci_upper']:.4f}]")
    print(f"  ρ  = {rho_est['mean']:.4f} [{rho_est['ci_lower']:.4f}, {rho_est['ci_upper']:.4f}]")
    print("="*60)

    return {
        # PGS weights
        'weights_1': weights_1,
        'weights_2': weights_2,

        # Parameter estimates
        'h2_1_est': h2_1_est,
        'h2_2_est': h2_2_est,
        'p_1_est': p_1_est,
        'p_2_est': p_2_est,
        'alpha_1_est': alpha_1_est,
        'alpha_2_est': alpha_2_est,
        'lambda_est': lambda_est,
        'rho_est': rho_est,

        # PGS variances
        'pgs_1_var': pgs_1_var,
        'pgs_2_var': pgs_2_var,

        # Per-chain results
        'gamma_1_post_chains': gamma_1_post_chains,
        'gamma_2_post_chains': gamma_2_post_chains,
        'h2_1_samples': h2_1_samples,
        'h2_2_samples': h2_2_samples,
        'p_1_samples': p_1_samples,
        'p_2_samples': p_2_samples,
        'alpha_1_samples': alpha_1_samples,
        'alpha_2_samples': alpha_2_samples,
        'lambda_samples': lambda_samples,
        'rho_samples': rho_samples,

        # QC-filtered data
        'gwas_df': gwas_df,
    }
