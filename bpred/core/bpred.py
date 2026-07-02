"""
Bpred: Bayesian PGS training with automatic parameter inference

This module implements the Bpred algorithm for polygenic score training.
It uses a Gibbs sampler to infer:
- h² (SNP heritability)
- p (polygenicity - proportion of causal variants)
- α (MAF-dependent effect size scaling parameter)

The implementation is inspired by LDpred2-auto:
Privé et al. (2023) "Inferring disease architecture and predictive ability with LDpred2-auto"
"""

import functools
import numpy as np
import pandas as pd
import threadpoolctl
import time
from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass
import warnings
import numba
from scipy.optimize import minimize

from . import ldref


def _blas_single_threaded(fn):
    """Run `fn` with BLAS pinned to a single thread for the duration of the call.

    The samplers drive their own parallelism (numba over chain x block, and a
    ThreadPoolExecutor for the cross-trait R^-1 z solve); letting BLAS also
    spawn threads inside those regions oversubscribes the CPU. Scoping the limit
    to the call -- rather than applying it at import time -- avoids mutating the
    process-global BLAS thread count for unrelated code that imports this module.
    """
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with threadpoolctl.threadpool_limits(limits=1, user_api='blas'):
            return fn(*args, **kwargs)
    return wrapper

@dataclass
class BpredConfig:
    """Configuration for Bpred algorithm"""
    # Sampling parameters
    burn_in: int = 500
    num_iter: int = 500

    # Chain parameters
    num_chains: int = 30
    vec_p_init: Optional[np.ndarray] = None  # Initial polygenicity values for each chain
    h2_init: float = 0.1  # Initial heritability estimate
    num_threads: int = -1  # Number of threads for Numba parallelization (-1 = auto: use all available cores)
    seed: Optional[int] = None  # RNG seed for reproducible runs (None = nondeterministic)

    # Robustness parameters
    shrink_corr: float = 1.0  # Shrinkage for off-diagonal LD correlations (0.95 = 5% shrinkage)

    # Parameter bounds
    p_bounds: Tuple[float, float] = (1e-5, 0.99)
    alpha_bounds: Tuple[float, float] = (-1.5, 0.5)

    # Hyperparameter sampling: if True, draw (α, σ²) and p from their conditional
    # posteriors each iteration (Laplace / Beta) instead of using point estimates.
    sample_hyperparams: bool = False

    # SNP QC parameters (LDpred2-auto consistency checks)
    enable_qc: bool = True  # Whether to apply QC filtering
    qc_min_sd_ratio: float = 0.5  # Minimum sd_ss / sd_ref ratio
    qc_max_sd_offset: float = 0.1  # Maximum sd_ss - sd_ref offset
    qc_min_sd_ss: float = 0.1  # Minimum absolute sd_ss
    qc_min_sd_ref: float = 0.05  # Minimum absolute sd_ref

    def __post_init__(self):
        if self.vec_p_init is None:
            self.vec_p_init = np.full(self.num_chains, 0.01, dtype='float32')


# ============================================================================
# Numba kernel for per-SNP Gibbs updates
# ============================================================================

@numba.njit(parallel=True, fastmath=True)
def _gibbs_update_gammas(
        gamma_chains, causal_chains, residuals,
        alpha_chains, sigma2_beta_chains, p_chains,
        R, block_sizes, block_starts, window_starts, window_widths, row_idxs,
        se, S, S_reciprocal,
        seeds
):
    """One Gibbs iteration of per-SNP gamma/causal updates, parallel over (chain, block).

    Blocks are independent under block-diagonal LD and the Gibbs scan is sequential only
    within a block, so each (chain, block) is an independent task writing a disjoint slice.
    LD is stored windowed: row i's nonzeros are the band [window_starts[i], +window_widths[i]).
    """
    n_chains = gamma_chains.shape[0]
    n_blocks = block_sizes.shape[0]

    for t in numba.prange(n_chains * n_blocks):
        c = t // n_blocks
        b = t % n_blocks
        m = block_sizes[b]
        block_start = block_starts[b]

        alpha = alpha_chains[c]
        sigma2 = sigma2_beta_chains[c]
        log_odds_base = np.log(p_chains[c] / (1.0 - p_chains[c]))

        np.random.seed(seeds[c, b])
        uniform_samples = np.random.rand(m).astype(np.float32)
        normal_samples = np.random.randn(m).astype(np.float32)

        for r in range(m):
            i = block_start + r

            se_i = se[i]
            S_i = S[i]

            residual = residuals[c, i] + gamma_chains[c, i]

            var_prior = sigma2 * S_i ** (2 * alpha)
            var_likelihood = se_i * se_i
            var_total = var_likelihood + var_prior

            log_BF = 0.5 * np.log(var_likelihood / var_total)
            log_BF += 0.5 * residual * residual * (1.0/var_likelihood - 1.0/var_total)

            log_odds = log_odds_base + log_BF
            prob_causal = 1.0 / (1.0 + np.exp(-log_odds))
            is_causal = uniform_samples[r] < prob_causal

            if is_causal:
                post_var = 1.0 / (1.0/var_prior + 1.0/var_likelihood)
                post_mean = post_var * residual / var_likelihood
                gamma_new = normal_samples[r] * np.sqrt(post_var) + post_mean
            else:
                gamma_new = 0.0

            gamma_old = gamma_chains[c, i]
            gamma_chains[c, i] = gamma_new
            causal_chains[c, i] = is_causal

            delta = gamma_new - gamma_old
            if delta != 0.0:
                ws = window_starts[i]
                ww = window_widths[i]
                rp = row_idxs[i]
                residuals[c, ws:ws + ww] -= R[rp:rp + ww] * S_i * S_reciprocal[ws:ws + ww] * delta


# ============================================================================
# Parameter update functions (scipy-based)
# ============================================================================

def _alpha_sigma2_neg_ll(theta, gamma_sq, log_var_causal, n_causal):
    """Negative log-likelihood and gradient for (α, log σ²)."""
    alpha, log_sigma2 = theta
    sigma2 = np.exp(log_sigma2)
    exp_terms = np.exp(-alpha * log_var_causal)
    weighted_sum = gamma_sq @ exp_terms
    weighted_log_var_sum = (gamma_sq * log_var_causal) @ exp_terms
    sum_log_var = log_var_causal.sum()

    neg_ll = n_causal * log_sigma2 + alpha * sum_log_var + weighted_sum / sigma2
    neg_grad = np.array([
        sum_log_var - weighted_log_var_sum / sigma2,
        n_causal - weighted_sum / sigma2
    ])
    return neg_ll, neg_grad


def _laplace_draw_2d(mean, H, bounds, rng, max_tries=10):
    """Draw from the 2-D Gaussian N(mean, H⁻¹) truncated to a box.

    H is the Hessian of the negative log-likelihood at the MLE (= conditional
    posterior precision under a flat prior). Draws are rejection-sampled to stay
    within `bounds`; falls back to `mean` if H is not PD or no draw is accepted.
    """
    det = H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]
    if not (det > 0.0 and H[0, 0] > 0.0):
        return mean
    # Covariance = H⁻¹ (closed form for 2×2)
    C = np.array([[H[1, 1], -H[0, 1]], [-H[1, 0], H[0, 0]]]) / det
    try:
        L = np.linalg.cholesky(C)
    except np.linalg.LinAlgError:
        return mean
    (lo0, hi0), (lo1, hi1) = bounds
    for _ in range(max_tries):
        cand = mean + L @ rng.standard_normal(2)
        if lo0 <= cand[0] <= hi0 and lo1 <= cand[1] <= hi1:
            return cand
    return mean


def _update_alpha_sigma2(gamma, causal_mask, alpha_current, sigma2_current,
                          log_var, alpha_min, alpha_max, rng=None):
    """Update (α, σ²_β) by MLE, or by a Laplace draw from the conditional
    posterior N(MLE, H⁻¹) when an rng is supplied.

    The Hessian in (α, log σ²) is (1/σ²)·[[W₂, W₁], [W₁, W₀]] where
    Wₘ = Σ_causal γ²·(log Sⱼ²)^m·Sⱼ^(−2α); W₀, W₁ are already formed by the gradient.
    """
    causal_idx = np.where(causal_mask)[0]
    n_causal = len(causal_idx)
    if n_causal < 10:
        return alpha_current, sigma2_current

    gamma_sq = gamma[causal_idx].astype(np.float64) ** 2
    log_var_causal = log_var[causal_idx].astype(np.float64)

    theta0 = np.array([float(alpha_current), float(np.log(sigma2_current))])
    result = minimize(
        _alpha_sigma2_neg_ll, theta0,
        args=(gamma_sq, log_var_causal, n_causal),
        jac=True, method='L-BFGS-B',
        bounds=[(alpha_min, alpha_max), (None, None)],
        options={'maxiter': 10}
    )

    if rng is None:
        return np.float32(result.x[0]), np.float32(np.exp(result.x[1]))

    # Laplace draw from the (α, log σ²) conditional posterior
    alpha_hat, log_sig2_hat = result.x
    e = np.exp(-alpha_hat * log_var_causal)
    W0 = gamma_sq @ e
    W1 = (gamma_sq * log_var_causal) @ e
    W2 = (gamma_sq * log_var_causal ** 2) @ e
    H = np.array([[W2, W1], [W1, W0]]) / np.exp(log_sig2_hat)
    alpha_new, log_sig2_new = _laplace_draw_2d(
        result.x, H, ((alpha_min, alpha_max), (-np.inf, np.inf)), rng
    )
    return np.float32(alpha_new), np.float32(np.exp(log_sig2_new))


# ============================================================================
# Helper Functions
# ============================================================================

def qc_filter_snps(gwas_df: pd.DataFrame,
                   ref_af_col: str = 'af',
                   min_sd_ratio: float = 0.5,
                   max_sd_offset: float = 0.1,
                   min_sd_ss: float = 0.1,
                   min_sd_ref: float = 0.05) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Filter SNPs based on allele frequency consistency checks (LDpred2-auto QC)

    Compares GWAS-inferred SD with reference panel SD to detect problematic
    variants (mismatched AF, inflated SE, poor imputation, etc.)
    """
    n_input = len(gwas_df)

    # Compute standard deviations
    af = gwas_df[ref_af_col].to_numpy(dtype=np.float32)
    sd_ref = np.sqrt(2 * af * (1 - af))

    # sd_ss: GWAS-inferred SD from standard errors
    n_eff = gwas_df['N_eff'].to_numpy(dtype=np.float32)
    se = gwas_df['se'].to_numpy(dtype=np.float32)
    sd_ss = 1.0 / np.sqrt(n_eff * se**2)

    # Flag problematic variants
    is_bad = (
        (sd_ss < min_sd_ratio * sd_ref) |
        (sd_ss > sd_ref + max_sd_offset) |
        (sd_ss < min_sd_ss) |
        (sd_ref < min_sd_ref)
    )

    # Count failures
    check1_fail = np.sum(sd_ss < min_sd_ratio * sd_ref)
    check2_fail = np.sum(sd_ss > sd_ref + max_sd_offset)
    check3_fail = np.sum(sd_ss < min_sd_ss)
    check4_fail = np.sum(sd_ref < min_sd_ref)

    n_bad = np.sum(is_bad)
    n_good = n_input - n_bad

    gwas_df_filtered = gwas_df[~is_bad].reset_index(drop=True)

    qc_stats = {
        'n_input': n_input,
        'n_filtered': n_bad,
        'n_retained': n_good,
        'pct_filtered': 100 * n_bad / n_input if n_input > 0 else 0,
        'check1_sd_too_small': check1_fail,
        'check2_sd_too_large': check2_fail,
        'check3_absolute_too_small': check3_fail,
        'check4_rare_in_ref': check4_fail
    }

    return gwas_df_filtered, qc_stats


def compute_pgs_var(weights: np.ndarray,
                    gwas_df: pd.DataFrame,
                    ld) -> float:
    """
    Compute PGS variance = beta^T @ Sigma @ beta using block-diagonal LD.

    Args:
        weights: Posterior mean PGS weights
        gwas_df: DataFrame with 'af' column
        ld: BlockLD containing LD correlations
    """
    af = gwas_df['af'].to_numpy(dtype='float32')
    std = np.sqrt(2 * af * (1 - af))
    weighted_beta = weights * std

    pgs_var = 0.0
    for start, R in ld.iter_blocks():
        m = R.shape[0]
        wb = weighted_beta[start:start + m]
        pgs_var += float(wb @ (R @ wb))

    return pgs_var


# ============================================================================
# Main Function
# ============================================================================

@_blas_single_threaded
def bpred(gwas_df: pd.DataFrame,
          config: Optional[BpredConfig] = None) -> Dict:
    """
    Run Bpred algorithm.

    Parameters:
    -----------
    gwas_df : DataFrame with GWAS summary statistics
              Must have columns: ['ldref_id', 'chr', 'pos_hg19', 'beta', 'se', 'af', 'N_eff']
    config : BpredConfig (optional)

    Returns:
    --------
    dict containing:
        - weights: Posterior mean PGS weights (per-allele)
        - causal_prob: Posterior probability of each variant being causal
        - h2_est: Estimated heritability with credible interval
        - p_est: Estimated polygenicity with credible interval
        - alpha_est: Estimated MAF-dependence with credible interval
        - pgs_var: Variance of the polygenic score
        - chain_results: Results from individual chains
    """
    if config is None:
        config = BpredConfig()

    print(f"Running Bpred with {config.num_chains} chains")
    print(f"GWAS: {len(gwas_df)} SNPs (before QC)")

    # QC filtering
    if config.enable_qc:
        print("\nRunning SNP QC filtering...")
        gwas_df, qc_stats = qc_filter_snps(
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

    # Load windowed block-diagonal LD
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
    print(f"Average block size: {block_sizes.mean():.1f} SNPs")

    # Apply LD shrinkage
    if config.shrink_corr < 1.0:
        print(f"Applying LD shrinkage: {config.shrink_corr:.2f}")
        ld.apply_shrinkage(config.shrink_corr)

    # Extract GWAS data
    beta = gwas_df['beta'].to_numpy(dtype=np.float32)
    se = gwas_df['se'].to_numpy(dtype=np.float32)
    af = gwas_df['af'].to_numpy(dtype=np.float32)
    n_eff = gwas_df['N_eff'].to_numpy(dtype=np.float32)
    S = np.sqrt(2 * af * (1 - af))
    S_reciprocal = (1.0 / S).astype(np.float32)
    S_squared = S ** 2
    log_var = 2 * np.log(S, dtype=np.float32)
    n_snps = len(gwas_df)
    n_chains = config.num_chains

    # Initialize chains
    gamma_chains = np.zeros((n_chains, n_snps), dtype=np.float32)
    causal_chains = np.zeros((n_chains, n_snps), dtype=bool)
    residuals = np.tile(beta, (n_chains, 1)).astype(np.float32)

    h2_chains = np.full(n_chains, config.h2_init, dtype=np.float32)

    p_chains = np.clip(config.vec_p_init, *config.p_bounds).astype(np.float32)
    alpha_chains = np.zeros(n_chains, dtype=np.float32)

    S_squared_sum = np.sum(S_squared)
    sigma2_beta_chains = h2_chains / (p_chains * S_squared_sum)

    # Allocate accumulator arrays
    sum_gamma = np.zeros((n_chains, n_snps), dtype=np.float32)
    sum_causal = np.zeros((n_chains, n_snps), dtype=np.int32)
    sum_h2 = np.zeros(n_chains, dtype=np.float32)
    sum_p = np.zeros(n_chains, dtype=np.float32)
    sum_alpha = np.zeros(n_chains, dtype=np.float32)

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

    # Master RNG: drives both the per-iteration Gibbs seeds and the
    # conditional-posterior draws, so config.seed makes a run reproducible.
    rng = np.random.default_rng(config.seed)
    hyper_rng = rng if config.sample_hyperparams else None

    for iteration in range(total_iter):
        # Phase 1: per-SNP gamma updates (numba, parallel over chain x block)
        seeds = rng.integers(0, 2**31, size=(n_chains, n_blocks), dtype=np.int64)
        _gibbs_update_gammas(
            gamma_chains, causal_chains, residuals,
            alpha_chains, sigma2_beta_chains, p_chains,
            R, block_sizes, block_starts, window_starts, window_widths, row_idxs,
            se, S, S_reciprocal,
            seeds
        )

        # Phase 2: global parameter updates

        # h² (vectorized over chains)
        h2_new = np.sum(S_squared * gamma_chains ** 2, axis=1)
        h2_chains[:] = h2_new.astype(np.float32)

        # p (vectorized over chains): posterior mean, or Beta(1+k, 1+(M−k)) draw
        n_causal = np.sum(causal_chains, axis=1)
        if hyper_rng is None:
            p_new = (n_causal + 1) / (n_snps + 2)
        else:
            p_new = hyper_rng.beta(1 + n_causal, 1 + (n_snps - n_causal))
        p_chains[:] = np.clip(p_new, p_min, p_max).astype(np.float32)

        # (α, σ²) per chain (scipy MLE, or Laplace draw if sampling)
        for c in range(n_chains):
            alpha_chains[c], sigma2_beta_chains[c] = _update_alpha_sigma2(
                gamma_chains[c], causal_chains[c],
                alpha_chains[c], sigma2_beta_chains[c],
                log_var, alpha_min, alpha_max, hyper_rng
            )

        # Accumulate samples after burn-in
        if iteration >= config.burn_in:
            sum_gamma += gamma_chains
            sum_causal += causal_chains.astype(np.int32)
            sum_h2 += h2_chains
            sum_p += p_chains
            sum_alpha += alpha_chains

    elapsed = time.time() - start_time
    print(f"\nCompleted in {elapsed:.2f}s ({elapsed/total_iter:.2f}s per iteration)")

    # Compile results per chain by averaging accumulated sums
    chain_results = []
    for c in range(n_chains):
        gamma_post_mean = sum_gamma[c, :] / config.num_iter
        h2_post_mean = sum_h2[c] / config.num_iter
        p_post_mean = sum_p[c] / config.num_iter
        alpha_post_mean = sum_alpha[c] / config.num_iter
        causal_prob_c = sum_causal[c, :].astype(np.float32) / config.num_iter

        chain_results.append({
            'gamma_post_mean': gamma_post_mean,
            'h2_post_mean': h2_post_mean,
            'p_post_mean': p_post_mean,
            'alpha_post_mean': alpha_post_mean,
            'causal_prob': causal_prob_c
        })

    # Aggregate results across all chains
    all_gamma = np.vstack([r['gamma_post_mean'] for r in chain_results])
    all_h2 = np.array([r['h2_post_mean'] for r in chain_results])
    all_p = np.array([r['p_post_mean'] for r in chain_results])
    all_alpha = np.array([r['alpha_post_mean'] for r in chain_results])
    all_causal_prob = np.vstack([r['causal_prob'] for r in chain_results])

    # Posterior means
    weights = np.mean(all_gamma, axis=0)
    causal_prob = np.mean(all_causal_prob, axis=0)

    # Parameter estimates with credible intervals
    h2_est = {
        'mean': np.mean(all_h2),
        'median': np.median(all_h2),
        'ci_lower': np.quantile(all_h2, 0.025),
        'ci_upper': np.quantile(all_h2, 0.975)
    }

    p_est = {
        'mean': np.mean(all_p),
        'median': np.median(all_p),
        'ci_lower': np.quantile(all_p, 0.025),
        'ci_upper': np.quantile(all_p, 0.975)
    }

    alpha_est = {
        'mean': np.mean(all_alpha),
        'median': np.median(all_alpha),
        'ci_lower': np.quantile(all_alpha, 0.025),
        'ci_upper': np.quantile(all_alpha, 0.975)
    }

    # Compute PGS variance
    print("\nComputing PGS variance...")
    pgs_var = compute_pgs_var(weights, gwas_df, ld)

    print("\n" + "="*60)
    print("Bpred Results:")
    print("="*60)
    print(f"h² = {h2_est['mean']:.4f} [{h2_est['ci_lower']:.4f}, {h2_est['ci_upper']:.4f}]")
    print(f"p  = {p_est['mean']:.4f} [{p_est['ci_lower']:.4f}, {p_est['ci_upper']:.4f}]")
    print(f"α  = {alpha_est['mean']:.4f} [{alpha_est['ci_lower']:.4f}, {alpha_est['ci_upper']:.4f}]")
    print(f"PGS variance = {pgs_var:.4f}")
    print(f"Number of likely causal variants: {np.sum(causal_prob > 0.5):.0f}")
    print("="*60)

    return {
        'weights': weights,
        'causal_prob': causal_prob,
        'h2_est': h2_est,
        'p_est': p_est,
        'alpha_est': alpha_est,
        'pgs_var': pgs_var,
        'chain_results': chain_results,
        'gwas_df': gwas_df
    }
