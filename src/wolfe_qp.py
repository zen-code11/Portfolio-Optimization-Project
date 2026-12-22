"""From-scratch Wolfe's Algorithm for Markowitz QP built on Revised Simplex.

Solves the README portfolio optimization quadratic program:
    minimize    w^T Sigma w
    subject to  sum(w_i) = 1
                r^T w >= target_return
                0 <= w_i <= max_weight   (optional upper bound)

By forming the linear KKT conditions and minimizing artificial stationarity
variables with the restricted basis entry rule (complementary slackness)
on top of the Two-Phase Revised Simplex engine in `src.simplex`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .simplex import (
    ProductFormBasis,
    _remove_artificials,
    _run_simplex_phase,
)


@dataclass
class WolfeQPResult:
    """Result of Wolfe's Algorithm for convex quadratic programming."""

    status: str  # "optimal" | "infeasible" | "max_iter"
    w: Optional[np.ndarray]
    variance: float
    iterations: int
    kkt_residual: float
    eta_refactorizations: int
    elapsed_ms: float
    message: str = ""


def solve_markowitz_wolfe(
    cov_matrix: np.ndarray,
    expected_returns: np.ndarray,
    target_return: float,
    max_weight: float = 1.0,
    use_eta_updates: bool = True,
    refactor_interval: int = 25,
    max_iter: int = 5000,
    tol: float = 1e-9,
) -> WolfeQPResult:
    """Solve Markowitz minimum-variance QP using Wolfe's Short-Form Algorithm."""
    t0 = time.perf_counter()

    Sigma = np.asarray(cov_matrix, dtype=float)
    r = np.asarray(expected_returns, dtype=float)
    n = len(r)

    if Sigma.shape != (n, n):
        raise ValueError(f"cov_matrix shape {Sigma.shape} does not match {n} returns.")

    # Objective: min w^T Sigma w  ==  min 0.5 * w^T Q w  with Q = 2 * Sigma
    Q = 2.0 * (0.5 * (Sigma + Sigma.T))
    # Tiny Tikhonov jitter only if Q is numerically singular (keeps Wolfe strictly valid)
    min_eig = float(np.min(np.linalg.eigvalsh(Q)))
    if min_eig < 1e-10:
        Q = Q + np.eye(n) * (1e-9 - min_eig)

    # Equality constraint: E w = e  =>  sum(w) = 1
    E = np.ones((1, n), dtype=float)
    e = np.array([1.0], dtype=float)

    # Inequality constraints: G w <= h
    #   -r^T w <= -target_return
    #   w_i    <= max_weight      (if max_weight < 1.0 - 1e-12)
    G_rows = [-r]
    h_vals = [-float(target_return)]
    if max_weight < 1.0 - 1e-12:
        for i in range(n):
            row = np.zeros(n, dtype=float)
            row[i] = 1.0
            G_rows.append(row)
            h_vals.append(float(max_weight))

    G = np.vstack(G_rows)
    h = np.array(h_vals, dtype=float)
    p = G.shape[0]  # number of inequality constraints
    m_eq = E.shape[0]  # 1

    # Full primal constraint system: A_p x_p = b_p,  x_p = [w (n), s (p)] >= 0
    #   [ E   0 ] [w] = [e]
    #   [ G   I ] [s] = [h]
    A_primal = np.block([
        [E, np.zeros((m_eq, p), dtype=float)],
        [G, np.eye(p, dtype=float)],
    ])
    b_primal = np.concatenate([e, h])
    m_p = m_eq + p
    n_p = n + p

    # Flip rows with negative RHS so b_primal >= 0 for Phase I
    neg_rows = b_primal < 0.0
    A_primal_p1 = A_primal.copy()
    b_primal_p1 = b_primal.copy()
    A_primal_p1[neg_rows] *= -1.0
    b_primal_p1[neg_rows] *= -1.0

    # --- Phase I: Find a basic primal-feasible solution (w0, s0) ---
    A_p1 = np.hstack([A_primal_p1, np.eye(m_p, dtype=float)])
    c_p1 = np.zeros(n_p + m_p, dtype=float)
    c_p1[n_p:] = 1.0
    basis_p1 = list(range(n_p, n_p + m_p))

    pfb_p1 = ProductFormBasis(
        m=m_p, use_eta_updates=use_eta_updates, refactor_interval=refactor_interval
    )
    status_p1, x_p1, basis_p1, iters_p1, msg_p1 = _run_simplex_phase(
        A_p1, b_primal_p1, c_p1, basis_p1, pfb_p1, max_iter=max_iter, tol=tol
    )

    art_sum = float(np.dot(c_p1, x_p1))
    if status_p1 != "optimal" or art_sum > 1e-6:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return WolfeQPResult(
            status="infeasible",
            w=None,
            variance=float("inf"),
            iterations=iters_p1,
            kkt_residual=float("inf"),
            eta_refactorizations=pfb_p1.refactorizations,
            elapsed_ms=elapsed,
            message=f"Target return / max weight constraints are infeasible. {msg_p1}",
        )

    # Remove artificial variables from the primal basis
    basis_p1, keep_rows = _remove_artificials(A_p1, basis_p1, pfb_p1, n_orig=n_p, tol=1e-8)
    A_p_clean = A_primal[keep_rows, :]
    b_p_clean = b_primal[keep_rows]
    basis_p_clean = [basis_p1[idx] for idx in keep_rows]
    m_p_clean = len(keep_rows)

    pfb_tmp = ProductFormBasis(m=m_p_clean, use_eta_updates=False)
    pfb_tmp.refactorize(A_p_clean, basis_p_clean)
    x_p0 = np.zeros(n_p, dtype=float)
    x_p0[basis_p_clean] = np.maximum(pfb_tmp.ftran(b_p_clean), 0.0)
    w0 = x_p0[:n]

    # --- Phase II: Wolfe's KKT System with Restricted Basis Entry ---
    # Variable ordering:
    #   [ w (n) | s (p) | mu (p) | lam+ (m_eq) | lam- (m_eq) | v (n) | z (n) ]
    idx_w = slice(0, n)
    idx_s = slice(n, n + p)
    idx_mu = slice(n + p, n + 2 * p)
    idx_lamp = slice(n + 2 * p, n + 2 * p + m_eq)
    idx_lamm = slice(n + 2 * p + m_eq, n + 2 * p + 2 * m_eq)
    idx_v = slice(n + 2 * p + 2 * m_eq, 2 * n + 2 * p + 2 * m_eq)
    idx_z = slice(2 * n + 2 * p + 2 * m_eq, 3 * n + 2 * p + 2 * m_eq)

    total_vars = 3 * n + 2 * p + 2 * m_eq
    total_rows = m_p_clean + n

    # Stationarity: Q w + G^T mu + E^T (lam+ - lam-) - v + diag(sigma) z = 0
    # Choose sigma_i = -1 if (Q w0)_i >= 0 else +1 so z_i = |(Q w0)_i| >= 0 initially.
    qw0 = Q @ w0
    sigma = np.where(qw0 >= 0.0, -1.0, 1.0)

    A_w = np.zeros((total_rows, total_vars), dtype=float)
    b_w = np.zeros(total_rows, dtype=float)

    # Top rows: primal constraints (E w = e, G w + s = h)
    A_w[:m_p_clean, : n + p] = A_p_clean
    b_w[:m_p_clean] = b_p_clean

    # Bottom rows: KKT stationarity
    A_w[m_p_clean:, idx_w] = Q
    A_w[m_p_clean:, idx_mu] = G.T
    A_w[m_p_clean:, idx_lamp] = E.T
    A_w[m_p_clean:, idx_lamm] = -E.T
    A_w[m_p_clean:, idx_v] = -np.eye(n, dtype=float)
    A_w[m_p_clean:, idx_z] = np.diag(sigma)

    # Initial feasible basis: primal basis variables + all artificial z variables
    basis_w = list(basis_p_clean) + list(range(idx_z.start, idx_z.stop))

    # Build complementary pair lookup: w_i <-> v_i,  s_j <-> mu_j
    complement = np.full(total_vars, -1, dtype=int)
    for i in range(n):
        complement[idx_w.start + i] = idx_v.start + i
        complement[idx_v.start + i] = idx_w.start + i
    for j in range(p):
        complement[idx_s.start + j] = idx_mu.start + j
        complement[idx_mu.start + j] = idx_s.start + j

    def wolfe_eligible_mask(
        _A: np.ndarray, cur_basis: list[int], _x_b: np.ndarray
    ) -> np.ndarray:
        """Restrict entering variable if its complementary partner is in the basis."""
        mask = np.ones(total_vars, dtype=bool)
        basis_set = set(cur_basis)
        for col in range(total_vars):
            partner = complement[col]
            if partner != -1 and partner in basis_set:
                mask[col] = False
        # Never let artificial z variables re-enter the basis
        mask[idx_z] = False
        return mask

    c_w = np.zeros(total_vars, dtype=float)
    c_w[idx_z] = 1.0

    pfb_w = ProductFormBasis(
        m=total_rows, use_eta_updates=use_eta_updates, refactor_interval=refactor_interval
    )
    pfb_w.refactorize(A_w, basis_w)

    status_w, x_w, basis_w, iters_w, msg_w = _run_simplex_phase(
        A_w,
        b_w,
        c_w,
        basis_w,
        pfb_w,
        max_iter=max_iter,
        tol=tol,
        eligible_mask_fn=wolfe_eligible_mask,
    )

    w_opt = np.maximum(x_w[idx_w], 0.0)
    # Tiny normalization safeguard only if primal sum drifted by floating-point noise
    w_sum = float(np.sum(w_opt))
    if abs(w_sum - 1.0) > 1e-12 and w_sum > 0.0:
        w_opt = w_opt / w_sum

    kkt_residual = float(np.sum(x_w[idx_z]))
    opt_var = float(w_opt @ Sigma @ w_opt)
    total_iters = iters_p1 + iters_w
    elapsed = (time.perf_counter() - t0) * 1000.0
    total_refactors = pfb_p1.refactorizations + pfb_w.refactorizations

    final_status = "optimal" if (status_w == "optimal" and kkt_residual <= 1e-5) else status_w
    return WolfeQPResult(
        status=final_status,
        w=w_opt,
        variance=opt_var,
        iterations=total_iters,
        kkt_residual=kkt_residual,
        eta_refactorizations=total_refactors,
        elapsed_ms=elapsed,
        message=msg_w if final_status == "optimal" else f"KKT residual={kkt_residual:.3e}. {msg_w}",
    )
