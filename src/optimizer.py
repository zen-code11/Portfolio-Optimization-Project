"""Unified portfolio optimization pipeline: PCA -> Subset Selector -> Wolfe QP -> SciPy Parity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import minimize

from .data import MarketStats
from .pca_risk import PCARiskResult, fit_pca_covariance
from .selector import SubsetSelectionResult, select_best_subset
from .wolfe_qp import WolfeQPResult, solve_markowitz_wolfe


@dataclass
class SciPyComparison:
    """Parity check between our from-scratch Wolfe QP and SciPy SLSQP."""

    scipy_success: bool
    scipy_variance: float
    scipy_w: np.ndarray
    max_weight_diff: float
    variance_diff: float


@dataclass
class AllocationRow:
    """Per-asset allocation output including discrete share count."""

    asset: str
    weight: float
    target_amount: float
    price: float
    shares: int
    actual_amount: float
    expected_return: float
    volatility: float


@dataclass
class PortfolioReport:
    """Complete optimization report returned by `run_optimization`."""

    budget: float
    target_return: float
    max_risk: Optional[float]
    max_weight: float
    risk_free_rate: float
    pca: PCARiskResult
    selection: SubsetSelectionResult
    wolfe: WolfeQPResult
    wolfe_naive: Optional[WolfeQPResult]  # benchmark without eta updates
    scipy_cmp: SciPyComparison
    allocations: list[AllocationRow]
    achieved_return: float
    achieved_volatility: float
    achieved_variance: float
    sharpe_ratio: float
    leftover_cash: float
    meets_target: bool
    meets_risk_budget: bool
    feasible_return_range: tuple[float, float]


def solve_markowitz_scipy(
    cov_matrix: np.ndarray,
    expected_returns: np.ndarray,
    target_return: float,
    max_weight: float = 1.0,
) -> tuple[bool, np.ndarray, float]:
    """Reference SciPy SLSQP solver used strictly for parity verification."""
    Sigma = np.asarray(cov_matrix, dtype=float)
    r = np.asarray(expected_returns, dtype=float)
    n = len(r)

    def obj(w: np.ndarray) -> float:
        return float(w @ Sigma @ w)

    def grad(w: np.ndarray) -> np.ndarray:
        return 2.0 * (Sigma @ w)

    constraints = [
        {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        {"type": "ineq", "fun": lambda w: float(np.dot(r, w) - target_return)},
    ]
    bounds = [(0.0, max_weight) for _ in range(n)]
    w0 = np.full(n, 1.0 / n, dtype=float)

    res = minimize(
        obj,
        w0,
        jac=grad,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 2000},
    )
    w = np.maximum(res.x, 0.0)
    return bool(res.success), w, float(w @ Sigma @ w)


def compute_feasible_return_range(
    expected_returns: np.ndarray,
    max_weight: float,
) -> tuple[float, float]:
    """Compute [min_achievable_return, max_achievable_return] under box bounds."""
    def extreme_return(sorted_r: np.ndarray) -> float:
        rem = 1.0
        total = 0.0
        for ri in sorted_r:
            alloc = min(max_weight, rem)
            total += alloc * float(ri)
            rem -= alloc
            if rem <= 1e-12:
                break
        return total

    r_min = extreme_return(np.sort(expected_returns))
    r_max = extreme_return(np.sort(expected_returns)[::-1])
    return r_min, r_max


def compute_efficient_frontier(
    cov_matrix: np.ndarray,
    expected_returns: np.ndarray,
    max_weight: float = 0.25,
    n_points: int = 18,
) -> tuple[np.ndarray, np.ndarray]:
    """Sweep target return across feasible range using Wolfe QP."""
    r_min, r_max = compute_feasible_return_range(expected_returns, max_weight)
    # Trim slightly inside boundaries to avoid corner-point degeneracy
    targets = np.linspace(r_min + 1e-4, r_max - 1e-4, n_points)

    vols: list[float] = []
    rets: list[float] = []
    for t in targets:
        res = solve_markowitz_wolfe(cov_matrix, expected_returns, float(t), max_weight=max_weight)
        if res.status == "optimal" and res.w is not None:
            vols.append(float(np.sqrt(max(res.variance, 0.0))))
            rets.append(float(np.dot(expected_returns, res.w)))
    return np.array(vols), np.array(rets)


def _build_discrete_allocations(
    assets: list[str],
    weights: np.ndarray,
    prices: np.ndarray,
    expected_returns: np.ndarray,
    ann_volatility: np.ndarray,
    budget: float,
) -> tuple[list[AllocationRow], float]:
    """Convert continuous optimal weights into whole-share allocations and cash."""
    rows: list[AllocationRow] = []
    total_spent = 0.0
    for i, asset in enumerate(assets):
        w = float(weights[i])
        if w <= 1e-4:
            continue
        target_amt = w * budget
        price = float(prices[i])
        shares = int(target_amt // price) if price > 0 else 0
        actual_amt = shares * price
        total_spent += actual_amt
        rows.append(
            AllocationRow(
                asset=asset,
                weight=w,
                target_amount=target_amt,
                price=price,
                shares=shares,
                actual_amount=actual_amt,
                expected_return=float(expected_returns[i]),
                volatility=float(ann_volatility[i]),
            )
        )
    rows.sort(key=lambda r: r.weight, reverse=True)
    return rows, float(budget - total_spent)


def run_optimization(
    stats: MarketStats,
    budget: float = 100000.0,
    target_return: float = 0.18,
    max_risk: Optional[float] = 0.22,
    max_weight: float = 0.25,
    top_k: int = 12,
    risk_free_rate: float = 0.065,
    pca_components: Optional[int] = None,
    pca_variance_threshold: float = 0.85,
    must_include: Optional[list[str]] = None,
    benchmark_naive: bool = True,
) -> PortfolioReport:
    """Run the full portfolio optimization pipeline."""
    # 1. ML Step: PCA Factor Risk Model on the full candidate pool
    pca_res = fit_pca_covariance(
        stats.daily_returns,
        n_components=pca_components,
        variance_threshold=pca_variance_threshold,
    )

    # 2. DSA Step: Select best subset of K stocks using heap + greedy swap search
    selection = select_best_subset(
        assets=stats.assets,
        expected_returns=stats.expected_returns,
        cov_matrix=pca_res.cov_pca,
        ann_volatility=stats.ann_volatility,
        target_return=target_return,
        max_risk=max_risk,
        max_weight=max_weight,
        top_k=top_k,
        risk_free_rate=risk_free_rate,
        must_include=must_include if must_include is not None else ["Gold"],
    )

    sub_idx = selection.indices
    sub_assets = selection.assets
    sub_r = stats.expected_returns[sub_idx]
    sub_cov = pca_res.cov_pca[np.ix_(sub_idx, sub_idx)]
    sub_vol = stats.ann_volatility[sub_idx]
    sub_prices = stats.latest_prices[sub_idx]

    r_range = compute_feasible_return_range(sub_r, max_weight)

    # 3. OR Solver Step: Wolfe's Algorithm on Two-Phase Revised Simplex (with Eta-Matrix updates)
    wolfe_res = solve_markowitz_wolfe(
        cov_matrix=sub_cov,
        expected_returns=sub_r,
        target_return=target_return,
        max_weight=max_weight,
        use_eta_updates=True,
    )

    if wolfe_res.status != "optimal" or wolfe_res.w is None:
        raise RuntimeError(
            f"Wolfe QP did not reach optimality ({wolfe_res.status}): {wolfe_res.message}. "
            f"Feasible return range for selected subset: "
            f"[{r_range[0]*100:.2f}%, {r_range[1]*100:.2f}%]."
        )

    # Optional benchmark comparing Eta-Matrix product form vs naive full np.linalg.inv
    wolfe_naive: Optional[WolfeQPResult] = None
    if benchmark_naive:
        wolfe_naive = solve_markowitz_wolfe(
            cov_matrix=sub_cov,
            expected_returns=sub_r,
            target_return=target_return,
            max_weight=max_weight,
            use_eta_updates=False,
        )

    # 4. Parity Check against SciPy SLSQP
    sp_ok, sp_w, sp_var = solve_markowitz_scipy(
        cov_matrix=sub_cov,
        expected_returns=sub_r,
        target_return=target_return,
        max_weight=max_weight,
    )
    scipy_cmp = SciPyComparison(
        scipy_success=sp_ok,
        scipy_variance=sp_var,
        scipy_w=sp_w,
        max_weight_diff=float(np.max(np.abs(wolfe_res.w - sp_w))),
        variance_diff=float(abs(wolfe_res.variance - sp_var)),
    )

    # 5. Metrics & discrete share allocation
    w_opt = wolfe_res.w
    opt_ret = float(np.dot(sub_r, w_opt))
    opt_var = float(w_opt @ sub_cov @ w_opt)
    opt_vol = float(np.sqrt(max(opt_var, 0.0)))
    sharpe = (opt_ret - risk_free_rate) / opt_vol if opt_vol > 0 else 0.0

    allocations, leftover_cash = _build_discrete_allocations(
        assets=sub_assets,
        weights=w_opt,
        prices=sub_prices,
        expected_returns=sub_r,
        ann_volatility=sub_vol,
        budget=budget,
    )

    return PortfolioReport(
        budget=budget,
        target_return=target_return,
        max_risk=max_risk,
        max_weight=max_weight,
        risk_free_rate=risk_free_rate,
        pca=pca_res,
        selection=selection,
        wolfe=wolfe_res,
        wolfe_naive=wolfe_naive,
        scipy_cmp=scipy_cmp,
        allocations=allocations,
        achieved_return=opt_ret,
        achieved_volatility=opt_vol,
        achieved_variance=opt_var,
        sharpe_ratio=sharpe,
        leftover_cash=leftover_cash,
        meets_target=opt_ret >= target_return - 1e-4,
        meets_risk_budget=max_risk is None or opt_vol <= max_risk + 1e-4,
        feasible_return_range=r_range,
    )
