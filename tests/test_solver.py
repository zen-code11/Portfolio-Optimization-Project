"""Unit and parity tests for Revised Simplex, Eta-Matrix, Wolfe QP, PCA, and Selector."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from src.data import CANDIDATE_POOL, compute_statistics, generate_synthetic_market_data
from src.optimizer import run_optimization, solve_markowitz_scipy
from src.pca_risk import fit_pca_covariance
from src.simplex import solve_revised_simplex
from src.wolfe_qp import solve_markowitz_wolfe


def test_revised_simplex_matches_scipy_linprog() -> None:
    # Minimize -3x1 - 2x2  s.t.  2x1 + x2 + s1 = 100, x1 + x2 + s2 = 80, x1 + s3 = 40
    c = np.array([-3.0, -2.0, 0.0, 0.0, 0.0])
    A = np.array([
        [2.0, 1.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 1.0],
    ])
    b = np.array([100.0, 80.0, 40.0])

    res_eta = solve_revised_simplex(c, A, b, use_eta_updates=True)
    res_naive = solve_revised_simplex(c, A, b, use_eta_updates=False)
    ref = linprog(c, A_eq=A, b_eq=b, bounds=(0, None), method="highs")

    assert res_eta.status == "optimal"
    assert res_naive.status == "optimal"
    assert np.isclose(res_eta.obj, ref.fun, atol=1e-7)
    assert np.isclose(res_naive.obj, ref.fun, atol=1e-7)
    assert np.allclose(res_eta.x, ref.x, atol=1e-6)
    assert np.allclose(res_eta.x, res_naive.x, atol=1e-7)


def test_revised_simplex_infeasible_detection() -> None:
    c = np.array([1.0, 1.0])
    A = np.array([[1.0, 1.0], [1.0, 1.0]])
    b = np.array([2.0, 5.0])
    res = solve_revised_simplex(c, A, b)
    assert res.status == "infeasible"


def test_pca_covariance_is_symmetric_and_psd() -> None:
    prices = generate_synthetic_market_data(CANDIDATE_POOL, n_days=120, seed=7)
    stats = compute_statistics(prices)
    pca = fit_pca_covariance(stats.daily_returns, variance_threshold=0.85)

    assert pca.cov_pca.shape == (len(stats.assets), len(stats.assets))
    assert np.allclose(pca.cov_pca, pca.cov_pca.T, atol=1e-12)
    eigvals = np.linalg.eigvalsh(pca.cov_pca)
    assert np.all(eigvals > 0.0)
    assert pca.n_components >= 1
    assert pca.cond_pca <= pca.cond_sample * 1.01


def test_wolfe_qp_matches_scipy_slsqp() -> None:
    prices = generate_synthetic_market_data(dict(list(CANDIDATE_POOL.items())[:10]), n_days=252, seed=11)
    stats = compute_statistics(prices)
    pca = fit_pca_covariance(stats.daily_returns, n_components=3)

    target = float(np.median(stats.expected_returns))
    max_w = 0.25

    res_wolfe = solve_markowitz_wolfe(pca.cov_pca, stats.expected_returns, target, max_weight=max_w)
    ok, sp_w, sp_var = solve_markowitz_scipy(pca.cov_pca, stats.expected_returns, target, max_weight=max_w)

    assert ok
    assert res_wolfe.status == "optimal"
    assert res_wolfe.w is not None
    assert abs(np.sum(res_wolfe.w) - 1.0) < 1e-6
    assert np.dot(stats.expected_returns, res_wolfe.w) >= target - 1e-6
    assert np.max(res_wolfe.w) <= max_w + 1e-6
    assert abs(res_wolfe.variance - sp_var) < 1e-6
    assert np.max(np.abs(res_wolfe.w - sp_w)) < 1e-3


def test_wolfe_qp_infeasible_target() -> None:
    Sigma = np.eye(3) * 0.04
    r = np.array([0.05, 0.08, 0.10])
    res = solve_markowitz_wolfe(Sigma, r, target_return=0.25, max_weight=0.5)
    assert res.status == "infeasible"


def test_end_to_end_pipeline_synthetic() -> None:
    prices = generate_synthetic_market_data(CANDIDATE_POOL, n_days=252, seed=42)
    stats = compute_statistics(prices)
    report = run_optimization(
        stats=stats,
        budget=100000.0,
        target_return=0.18,
        max_weight=0.25,
        top_k=12,
        benchmark_naive=True,
    )

    assert report.wolfe.status == "optimal"
    assert report.wolfe_naive is not None
    assert report.wolfe_naive.status == "optimal"
    assert report.meets_target
    assert report.risk_explanation.diversification_benefit_pct > 0.0
    assert report.risk_explanation.risk_label in ("Low", "Moderate", "High")
    assert report.scipy_cmp.variance_diff < 1e-6
    assert report.leftover_cash >= 0.0
    assert len(report.selection.assets) == 12
