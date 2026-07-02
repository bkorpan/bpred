"""
Test the two-trait (λ, ρ) MLE against the canonical MVN log-pdf.

With λ₁=1 fixed, the shared model has:
- Trait 1: z₁ ~ N(R(γ₁/se₁ + pred_s/se₁), R)
- Trait 2: z₂ ~ N(R(γ₂/se₂ + λ·pred_s/se₂), R)

Generates synthetic (R, z₁, z₂, γ_s, γ₁, γ₂) with se·S = 1/√N (the constant
sample-size assumption), computes sufficient stats via _compute_sufficient_stats,
and checks that _lambda_rho_neg_ll matches multivariate_normal.logpdf up to a
constant across a grid of (λ, ρ).
"""

import numpy as np
from scipy.stats import multivariate_normal

from ..core.bpred_shared import (
    _compute_sufficient_stats, _lambda_rho_neg_ll,
)


def test_sufficient_stats_ll_matches_mvn():
    rng = np.random.default_rng(42)
    p = 200

    # Fundamental parameters
    _A = rng.standard_normal((p, p))
    R = _A @ _A.T + 3 * np.eye(p)
    af = rng.uniform(0.1, 0.9, p)
    S = np.sqrt(2 * af * (1 - af))
    N1, N2 = 50000, 30000
    se_1 = 1.0 / (np.sqrt(N1) * S)
    se_2 = 1.0 / (np.sqrt(N2) * S)
    gamma_s = rng.standard_normal(p) * 0.01
    gamma_1 = rng.standard_normal(p) * 0.01
    gamma_2 = rng.standard_normal(p) * 0.01
    beta_1 = rng.standard_normal(p) * 0.05
    beta_2 = rng.standard_normal(p) * 0.05
    z1 = beta_1 / se_1
    z2 = beta_2 / se_2

    # Precomputed once
    u1 = np.linalg.solve(R, z1)
    u2 = np.linalg.solve(R, z2)

    # LD predictions
    RS_gamma_s = R @ (S * gamma_s)
    RS_gamma_1 = R @ (S * gamma_1)
    RS_gamma_2 = R @ (S * gamma_2)
    pred_s = RS_gamma_s / S

    # Residuals with lambda_2=0 (so residuals include γ_s for trait 1 since λ₁=1)
    residuals_1 = beta_1 - RS_gamma_1 / S - pred_s  # λ₁=1: shared already subtracted
    residuals_2 = beta_2 - RS_gamma_2 / S

    # Sufficient stats at lambda_2_current=0
    ss = _compute_sufficient_stats(
        residuals_1, residuals_2, pred_s,
        gamma_s, gamma_1, gamma_2,
        se_1, se_2, u1, u2,
        np.float32(0.0),
    )

    def optimized(lam, rho):
        neg_ll, _ = _lambda_rho_neg_ll(
            np.array([lam, rho]), *ss, float(p)
        )
        return -neg_ll

    def canonical(lam, rho):
        # λ₁ = 1 fixed
        mu_z1 = (RS_gamma_1 / S + pred_s) / se_1
        mu_z2 = (RS_gamma_2 / S + lam * pred_s) / se_2
        mu = np.concatenate([mu_z1, mu_z2])
        Sigma = np.array([[1, rho], [rho, 1]])
        return multivariate_normal.logpdf(
            np.concatenate([z1, z2]), mean=mu, cov=np.kron(Sigma, R)
        )

    points = [(lam, rho)
              for lam in [-0.5, 0.0, 0.3, 0.7, 1.2]
              for rho in [-0.6, -0.2, 0.0, 0.3, 0.7]]

    canon = np.array([canonical(*pt) for pt in points])
    opt = np.array([optimized(*pt) for pt in points])
    diff = canon - opt

    print(f"n_points: {len(points)}")
    print(f"canonical - optimized: mean={diff.mean():.6f}, std={diff.std():.2e}")
    assert diff.std() < 1e-8, f"FAIL: std={diff.std():.2e}"
    print("PASS")


if __name__ == "__main__":
    test_sufficient_stats_ll_matches_mvn()
