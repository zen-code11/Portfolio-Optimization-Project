"""DSA-based stock subset selector for hitting target return within a risk budget.

Uses a max-heap (`heapq`) for risk-adjusted candidate ranking plus greedy
swap local search to select the best cardinality-constrained subset of K
assets from the full candidate pool.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .wolfe_qp import solve_markowitz_wolfe


@dataclass
class SubsetSelectionResult:
    """Best asset subset selected from the full candidate pool."""

    indices: list[int]
    assets: list[str]
    expected_return: float
    volatility: float
    sharpe: float
    meets_target_and_risk: bool
    candidates_evaluated: int


def _score_candidate_heap(
    expected_returns: np.ndarray,
    ann_volatility: np.ndarray,
    risk_free_rate: float,
    max_risk: Optional[float],
) -> list[int]:
    """Rank all assets using a max-heap keyed by risk-adjusted return score."""
    heap: list[tuple[float, int]] = []
    for i in range(len(expected_returns)):
        vol = max(float(ann_volatility[i]), 1e-6)
        sharpe = (float(expected_returns[i]) - risk_free_rate) / vol
        # Slight bonus for assets that individually sit within the risk budget
        risk_penalty = 0.0
        if max_risk is not None and vol > max_risk:
            risk_penalty = 0.35 * (vol - max_risk) / max(max_risk, 1e-6)
        score = sharpe - risk_penalty
        # Python's heapq is a min-heap, so negate score to pop best first
        heapq.heappush(heap, (-score, i))

    ranked: list[int] = []
    while heap:
        _, idx = heapq.heappop(heap)
        ranked.append(idx)
    return ranked


def select_best_subset(
    assets: list[str],
    expected_returns: np.ndarray,
    cov_matrix: np.ndarray,
    ann_volatility: np.ndarray,
    target_return: float,
    max_risk: Optional[float] = None,
    max_weight: float = 0.25,
    top_k: int = 12,
    risk_free_rate: float = 0.065,
    must_include: Optional[list[str]] = None,
    use_swap_search: bool = True,
) -> SubsetSelectionResult:
    """Select the best subset of `top_k` assets from a large pool.

    1. Ranks the full pool via a max-heap (`heapq`) by risk-adjusted return.
    2. Ensures `must_include` assets (e.g. Gold) are preserved in the subset.
    3. Ensures feasibility by including high-return assets if needed to clear
       `target_return` under `max_weight`.
    4. Optionally performs 1-for-1 greedy swap local search using the Wolfe QP
       solver to lower portfolio volatility while meeting `target_return`.
    """
    n_total = len(assets)
    k = max(2, min(int(top_k), n_total))
    must_include = must_include or []

    ranked = _score_candidate_heap(expected_returns, ann_volatility, risk_free_rate, max_risk)

    selected: list[int] = []
    for name in must_include:
        if name in assets:
            idx = assets.index(name)
            if idx not in selected and len(selected) < k:
                selected.append(idx)

    # Fill remaining slots from the heap-ranked pool
    for idx in ranked:
        if len(selected) >= k:
            break
        if idx not in selected:
            selected.append(idx)

    # Guarantee the chosen subset can mathematically reach target_return under max_weight
    def max_achievable_return(sub_idx: list[int]) -> float:
        sub_r = np.sort(expected_returns[sub_idx])[::-1]
        remaining = 1.0
        total_r = 0.0
        for ri in sub_r:
            alloc = min(max_weight, remaining)
            total_r += alloc * float(ri)
            remaining -= alloc
            if remaining <= 1e-12:
                break
        return total_r

    if max_achievable_return(selected) < target_return:
        high_ret_order = list(np.argsort(expected_returns)[::-1])
        locked = {assets.index(nm) for nm in must_include if nm in assets}
        for cand in high_ret_order:
            if max_achievable_return(selected) >= target_return:
                break
            if cand in selected:
                continue
            # Swap out the lowest-return non-locked asset in `selected`
            replaceable = [i for i in selected if i not in locked]
            if not replaceable:
                break
            worst = min(replaceable, key=lambda i: expected_returns[i])
            if expected_returns[cand] > expected_returns[worst]:
                selected[selected.index(worst)] = int(cand)

    def eval_subset(sub_idx: list[int]) -> tuple[bool, float, float]:
        sub_cov = cov_matrix[np.ix_(sub_idx, sub_idx)]
        sub_r = expected_returns[sub_idx]
        res = solve_markowitz_wolfe(
            cov_matrix=sub_cov,
            expected_returns=sub_r,
            target_return=target_return,
            max_weight=max_weight,
            use_eta_updates=True,
        )
        if res.status != "optimal" or res.w is None:
            return False, float("inf"), float("-inf")
        vol = float(np.sqrt(max(res.variance, 0.0)))
        ret = float(np.dot(sub_r, res.w))
        return True, vol, ret

    evaluated = 1
    ok, best_vol, best_ret = eval_subset(selected)

    # Lightweight 1-swap local search against the next best unselected candidates
    if use_swap_search and ok and k < n_total:
        locked = {assets.index(nm) for nm in must_include if nm in assets}
        pool_candidates = [i for i in ranked if i not in selected][: min(10, n_total - k)]
        for cand in pool_candidates:
            worst_pos = None
            best_trial_vol = best_vol
            best_trial_ret = best_ret
            for pos, cur_idx in enumerate(selected):
                if cur_idx in locked:
                    continue
                trial = selected.copy()
                trial[pos] = cand
                t_ok, t_vol, t_ret = eval_subset(trial)
                evaluated += 1
                if t_ok and t_vol < best_trial_vol - 1e-4:
                    worst_pos = pos
                    best_trial_vol = t_vol
                    best_trial_ret = t_ret
            if worst_pos is not None:
                selected[worst_pos] = cand
                best_vol = best_trial_vol
                best_ret = best_trial_ret

    meets = ok and (best_ret >= target_return - 1e-4) and (
        max_risk is None or best_vol <= max_risk + 1e-4
    )
    sharpe = (best_ret - risk_free_rate) / best_vol if (ok and best_vol > 0) else 0.0

    return SubsetSelectionResult(
        indices=selected,
        assets=[assets[i] for i in selected],
        expected_return=best_ret if ok else 0.0,
        volatility=best_vol if ok else float("inf"),
        sharpe=sharpe,
        meets_target_and_risk=meets,
        candidates_evaluated=evaluated,
    )
