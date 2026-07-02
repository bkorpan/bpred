"""
Simulate GWAS summary statistics from block-diagonal LD.

Model:
    beta_hat = S^-1 R S gamma + noise,   noise ~ N(0, (sigma_e^2 / n) S^-1 R S^-1)

Both the signal and the noise factor block by block (R is block-diagonal):
    signal_b    = S_b^-1 R_b (S_b gamma_b)
    raw_noise_b = S_b^-1 L_b z,   with R_b = L_b L_b' (Cholesky on the fly), z ~ N(0, I)
    noise_b     = sqrt(sigma_e^2 / n) * raw_noise_b
"""

import numpy as np
import pandas as pd
from scipy import stats

from ..core import ldref


def compute_S_from_af(af):
    """Genotype standard deviation from allele frequency: S = sqrt(2 p (1 - p))."""
    return np.sqrt(2 * af * (1 - af))


def sample_effects_with_architecture(S, p, h2, alpha):
    """Sample causal effects with frequency-dependent architecture.

    Each SNP is causal w.p. p; a causal SNP j has Var(gamma_j) = sigma2_beta * S_j^(2 alpha),
    with sigma2_beta set so E[genetic variance] = sum_causal Var(gamma_j) S_j^2 = h2.

    Returns (gamma, causal_mask).
    """
    n_snps = len(S)

    causal_mask = np.random.rand(n_snps) < p
    n_causal = causal_mask.sum()
    if n_causal == 0:
        return np.zeros(n_snps, dtype='float32'), causal_mask

    S_causal = S[causal_mask]
    var_weights = S_causal ** (2 * alpha)
    sigma2_beta = h2 / np.sum(S_causal ** (2 * alpha + 2))
    effect_vars = sigma2_beta * var_weights

    gamma = np.zeros(n_snps, dtype='float32')
    gamma[causal_mask] = (np.random.randn(n_causal) * np.sqrt(effect_vars)).astype('float32')
    return gamma, causal_mask


def _is_full_panel(snp_df):
    """True if snp_df is the whole reference panel in ldref_id order -- the only case
    the precomputed full-panel noise factors apply to (see ldref.load_chol_factors)."""
    ldref_ids = snp_df['ldref_id'].to_numpy()
    n_panel = len(ldref.get_ldref_snp_df(columns=['ldref_id']))
    return len(ldref_ids) == n_panel and ldref_ids[0] == 0 and ldref_ids[-1] == n_panel - 1


def _load_ld(snp_df, shrink_corr, ld):
    """Return a (possibly shrunk) BlockLD for snp_df, loading it if not provided."""
    if ld is None:
        ld = ldref.get_block_ld(snp_df)
        if shrink_corr < 1.0:
            ld.apply_shrinkage(shrink_corr)
    return ld


def compute_gwas_signal(snp_df, gamma, shrink_corr=0.99, ld=None):
    """Deterministic signal component: signal = S^-1 R S gamma, computed per LD block.

    Returns:
        signal:      expected beta-hat values, shape (n_snps,)
        Sigma_gamma: S R S gamma (= Sigma @ gamma), for validation, shape (n_snps,)
    """
    S = compute_S_from_af(snp_df['af'].to_numpy(dtype=np.float64))
    gamma = gamma.astype(np.float64)
    ld = _load_ld(snp_df, shrink_corr, ld)

    n_snps = len(snp_df)
    signal = np.zeros(n_snps)
    Sigma_gamma = np.zeros(n_snps)
    for start, R in ld.iter_blocks():
        m = R.shape[0]
        sl = slice(start, start + m)
        S_b = S[sl]
        RSg = R.astype(np.float64) @ (S_b * gamma[sl])   # R_b S_b gamma_b
        signal[sl] = RSg / S_b
        Sigma_gamma[sl] = S_b * RSg

    return signal.astype(np.float32), Sigma_gamma.astype(np.float32)


def sample_gwas_noise(snp_df, shrink_corr=0.99):
    """Sample unscaled GWAS noise: raw_noise = S^-1 B z, with B B' = R_b (PSD).

    Scale by sqrt(sigma_e^2 / n) to get the noise for sample size n. Operates on the
    full reference panel and uses the precomputed per-block factors
    (bpred.utils.precompute_cholesky); if they are missing for this shrink_corr they
    are built and cached on demand (factoring on the fly would otherwise repeat the
    slow per-block Cholesky/eigendecomposition on every call).
    """
    assert _is_full_panel(snp_df), \
        "sample_gwas_noise operates on the full reference panel (in ldref_id order)"

    factors = ldref.load_chol_factors(snp_df, shrink_corr)
    if factors is None:
        print(f"  No precomputed noise factors for shrink_corr={shrink_corr}; "
              f"building and caching them once (slow one-time step)...", flush=True)
        from ..utils import precompute_cholesky
        precompute_cholesky.main(shrink_corr=shrink_corr)
        factors = ldref.load_chol_factors(snp_df, shrink_corr)

    S = compute_S_from_af(snp_df['af'].to_numpy(dtype=np.float64))
    raw_noise = np.zeros(len(snp_df))
    for start, B in factors:
        m = B.shape[0]
        raw_noise[start:start + m] = (B.astype(np.float64) @ np.random.randn(m)) / S[start:start + m]
    return raw_noise.astype(np.float32)


def build_gwas_df(snp_df, signal, raw_noise, n_samples, sigma_e_sq=1.0):
    """Build a GWAS dataframe: beta_hat = signal + sqrt(sigma_e^2 / n) * raw_noise."""
    n_snps = len(snp_df)
    af = snp_df['af'].to_numpy(dtype='float32')
    S = compute_S_from_af(af)

    noise_scale = np.float32(np.sqrt(sigma_e_sq / n_samples))
    beta_hat = signal + noise_scale * raw_noise
    se = noise_scale / S

    z_score = beta_hat / se
    p_value = 2 * stats.norm.sf(np.abs(z_score))

    return pd.DataFrame({
        'ldref_id': snp_df['ldref_id'].values,
        'rsid': snp_df['rsid'].values,
        'chr': snp_df['chr'].values,
        'pos_hg19': snp_df['pos_hg19'].values,
        'pos_hg38': snp_df['pos_hg38'].values,
        'ref': snp_df['ref'].values,
        'alt': snp_df['alt'].values,
        'beta': beta_hat,
        'se': se,
        'z_score': z_score,
        'p_value': p_value,
        'af': af,
        'N_eff': np.full(n_snps, n_samples, dtype='float32'),
    })


def simulate_gwas(snp_df, p, h2, alpha, n_samples, shrink_corr=0.99,
                  sigma_e_sq=1.0):
    """Simulate GWAS summary statistics for the SNPs in snp_df.

    Convenience wrapper. For sample-size sweeps, call the component functions
    (sample_effects_with_architecture, compute_gwas_signal, sample_gwas_noise,
    build_gwas_df) directly so signal and noise are reused across sample sizes.

    Returns (gwas_df, gamma, causal_mask, Sigma_gamma).
    """
    S = compute_S_from_af(snp_df['af'].to_numpy(dtype=np.float64))
    gamma, causal_mask = sample_effects_with_architecture(S, p, h2, alpha)
    print(f"Sampled {causal_mask.sum()} causal SNPs ({100 * causal_mask.mean():.2f}%)")

    print("Loading block-diagonal LD...")
    ld = ldref.get_block_ld(snp_df)
    if shrink_corr < 1.0:
        ld.apply_shrinkage(shrink_corr)

    print("Computing signal...")
    signal, Sigma_gamma = compute_gwas_signal(snp_df, gamma, ld=ld)
    print("Sampling noise...")
    raw_noise = sample_gwas_noise(snp_df)

    gwas_df = build_gwas_df(snp_df, signal, raw_noise, n_samples, sigma_e_sq)
    return gwas_df, gamma, causal_mask, Sigma_gamma


if __name__ == '__main__':
    print("Loading data...")
    snp_df = ldref.get_ldref_snp_df()
    print(f"Loaded {len(snp_df)} SNPs\n")

    p, h2, alpha, n_samples = 0.01, 0.5, -0.5, 100000
    print(f"Simulation parameters: p={p} h2={h2} alpha={alpha} N={n_samples}\n")

    gwas_df, gamma, causal_mask, _ = simulate_gwas(snp_df, p, h2, alpha, n_samples)

    S = compute_S_from_af(gwas_df['af'].to_numpy())
    realized_h2 = np.sum(gamma ** 2 * S ** 2)
    print(f"\nSimulation results:")
    print(f"  Realized h2 = {realized_h2:.4f} (target: {h2})")
    print(f"  Mean |beta|: {np.abs(gwas_df['beta']).mean():.6f}")
    print(f"  Max |beta|: {np.abs(gwas_df['beta']).max():.4f}")
    print(f"  Correlation(gamma, beta): {np.corrcoef(gamma, gwas_df['beta'])[0,1]:.4f}")

    gwas_df.to_csv('simulated_gwas.csv', index=False)
    np.savez('simulated_gwas_truth.npz', gamma=gamma, causal_mask=causal_mask,
             p=p, h2=h2, alpha=alpha, n_samples=n_samples)
    print("\nSaved to simulated_gwas.csv and simulated_gwas_truth.npz")
