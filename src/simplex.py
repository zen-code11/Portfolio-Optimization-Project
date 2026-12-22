"""From-scratch Two-Phase Revised Simplex LP solver with Product-Form (Eta-Matrix) updates."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np


@dataclass
class EtaVector:
    """Sparse representation of an elementary pivot transformation E^{-1}.

    E^{-1} equals the identity matrix except in column `pivot_row`, which is
    stored using only its nonzero indices and values.
    """

    pivot_row: int
    indices: np.ndarray
    values: np.ndarray
    pivot_eta: float

    @classmethod
    def from_pivot(cls, d: np.ndarray, pivot_row: int, tol: float = 1e-12) -> "EtaVector":
        pivot_val = d[pivot_row]
        if abs(pivot_val) < tol:
            raise np.linalg.LinAlgError(f"Near-zero pivot element: {pivot_val:.3e}")

        eta = -d / pivot_val
        pivot_eta = 1.0 / pivot_val
        eta[pivot_row] = pivot_eta

        nz = np.flatnonzero(np.abs(eta) > 1e-15)
        return cls(
            pivot_row=pivot_row,
            indices=nz,
            values=eta[nz].copy(),
            pivot_eta=float(pivot_eta),
        )

    def apply_ftran(self, v: np.ndarray) -> np.ndarray:
        """Compute E^{-1} @ v in O(nnz(eta)) time."""
        v_r = v[self.pivot_row]
        if abs(v_r) <= 1e-15:
            return v
        out = v.copy()
        out[self.indices] += self.values * v_r
        # Undo the self-addition at pivot_row and set to pivot_eta * v_r
        out[self.pivot_row] = self.pivot_eta * v_r
        return out

    def apply_btran(self, y: np.ndarray) -> np.ndarray:
        """Compute y^T @ E^{-1} in O(nnz(eta)) time."""
        out = y.copy()
        out[self.pivot_row] = float(np.dot(y[self.indices], self.values))
        return out


@dataclass
class ProductFormBasis:
    """Maintains B^{-1} as a base inverse followed by a stack of EtaVectors.

    When the stack reaches `refactor_interval`, B^{-1} is freshly refactorized
    from the current basis columns to prevent floating-point drift.
    """

    m: int
    use_eta_updates: bool = True
    refactor_interval: int = 25
    b0_inv: np.ndarray = field(init=False)
    eta_stack: list[EtaVector] = field(default_factory=list)
    refactorizations: int = 0

    def __post_init__(self) -> None:
        self.b0_inv = np.eye(self.m, dtype=float)

    def set_identity(self) -> None:
        self.b0_inv = np.eye(self.m, dtype=float)
        self.eta_stack.clear()

    def refactorize(self, A: np.ndarray, basis: list[int]) -> None:
        B = A[:, basis]
        self.b0_inv = np.linalg.inv(B)
        self.eta_stack.clear()
        self.refactorizations += 1

    def ftran(self, rhs: np.ndarray) -> np.ndarray:
        """Solve B @ u = rhs  <=>  u = E_k^{-1} ... E_1^{-1} B_0^{-1} rhs."""
        v = self.b0_inv @ rhs
        for eta in self.eta_stack:
            v = eta.apply_ftran(v)
        return v

    def btran(self, c_b: np.ndarray) -> np.ndarray:
        """Solve y^T @ B = c_B^T  <=>  y^T = c_B^T E_k^{-1} ... E_1^{-1} B_0^{-1}."""
        y = c_b.copy()
        for eta in reversed(self.eta_stack):
            y = eta.apply_btran(y)
        return y @ self.b0_inv

    def update(
        self,
        A: np.ndarray,
        basis: list[int],
        pivot_row: int,
        d: np.ndarray,
    ) -> None:
        """Update basis inverse after swapping column at `pivot_row`."""
        if not self.use_eta_updates:
            self.refactorize(A, basis)
            return

        if len(self.eta_stack) >= self.refactor_interval:
            self.refactorize(A, basis)
            return

        try:
            eta = EtaVector.from_pivot(d, pivot_row)
            self.eta_stack.append(eta)
        except np.linalg.LinAlgError:
            self.refactorize(A, basis)


@dataclass
class SimplexResult:
    """Result returned by the Two-Phase Revised Simplex solver."""

    status: str  # "optimal" | "infeasible" | "unbounded" | "max_iter"
    x: Optional[np.ndarray]
    obj: float
    iterations: int
    phase1_iterations: int
    basis: list[int]
    eta_refactorizations: int
    elapsed_ms: float
    message: str = ""


EligibleMaskFn = Callable[[np.ndarray, list[int], np.ndarray], np.ndarray]


def _run_simplex_phase(
    A: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    basis: list[int],
    pfb: ProductFormBasis,
    max_iter: int = 5000,
    tol: float = 1e-9,
    eligible_mask_fn: Optional[EligibleMaskFn] = None,
) -> tuple[str, np.ndarray, list[int], int, str]:
    """Run Revised Simplex pivots starting from an initial feasible basis."""
    m, n = A.shape
    stall_count = 0
    best_obj = float("inf")
    iters = 0

    for iters in range(1, max_iter + 1):
        # Basic solution: x_B = B^{-1} b
        x_b = pfb.ftran(b)
        x_b = np.where(np.abs(x_b) < 1e-12, 0.0, x_b)

        # Simplex multipliers: y^T = c_B^T B^{-1}
        c_b = c[basis]
        y = pfb.btran(c_b)

        # Reduced costs for non-basic variables: r_j = c_j - y^T A_j
        reduced = c - y @ A
        in_basis = np.zeros(n, dtype=bool)
        in_basis[basis] = True

        # Determine eligible entering variables
        eligible = (~in_basis) & (reduced < -tol)
        if eligible_mask_fn is not None:
            custom_mask = eligible_mask_fn(A, basis, x_b)
            eligible = eligible & custom_mask

        cand_indices = np.flatnonzero(eligible)
        if cand_indices.size == 0:
            # Verify primal residual; if drifted, refactorize once and retry
            x = np.zeros(n, dtype=float)
            x[basis] = np.maximum(x_b, 0.0)
            res = float(np.max(np.abs(A @ x - b)))
            if res > 1e-6:
                pfb.refactorize(A, basis)
                x_b = pfb.ftran(b)
                x = np.zeros(n, dtype=float)
                x[basis] = np.maximum(x_b, 0.0)
            return "optimal", x, basis, iters, "Optimal solution reached."

        cur_obj = float(np.dot(c_b, x_b))
        if cur_obj < best_obj - 1e-10:
            best_obj = cur_obj
            stall_count = 0
        else:
            stall_count += 1

        # Use Dantzig's steepest rule normally; switch to Bland's rule on stalling
        use_bland = stall_count > 15
        if use_bland:
            entering = int(cand_indices[0])
        else:
            entering = int(cand_indices[np.argmin(reduced[cand_indices])])

        # Pivot column: d = B^{-1} A_entering
        d = pfb.ftran(A[:, entering])

        # Minimum ratio test
        pos = np.flatnonzero(d > tol)
        if pos.size == 0:
            x = np.zeros(n, dtype=float)
            x[basis] = np.maximum(x_b, 0.0)
            return "unbounded", x, basis, iters, "LP is unbounded."

        ratios = x_b[pos] / d[pos]
        min_ratio = float(np.min(ratios))
        ties = pos[np.abs(ratios - min_ratio) <= 1e-11]

        if use_bland and ties.size > 1:
            # Bland's rule: pick leaving variable with smallest variable index
            pivot_row = int(min(ties, key=lambda r: basis[r]))
        else:
            # Harris-like preference for largest pivot element among ties for stability
            pivot_row = int(ties[np.argmax(d[ties])])

        basis[pivot_row] = entering
        try:
            pfb.update(A, basis, pivot_row, d)
        except np.linalg.LinAlgError:
            pfb.refactorize(A, basis)

    x_b = pfb.ftran(b)
    x = np.zeros(n, dtype=float)
    x[basis] = np.maximum(x_b, 0.0)
    return "max_iter", x, basis, iters, "Reached maximum iterations."


def _remove_artificials(
    A: np.ndarray,
    basis: list[int],
    pfb: ProductFormBasis,
    n_orig: int,
    tol: float = 1e-9,
) -> tuple[list[int], list[int]]:
    """Pivot out any artificial variables remaining in a degenerate Phase I basis.

    Returns (updated_basis, active_row_indices).
    """
    m = A.shape[0]
    keep_rows: list[int] = []

    for r in range(m):
        if basis[r] < n_orig:
            keep_rows.append(r)
            continue

        # Try replacing artificial variable basis[r] with any non-basic original column
        in_basis = set(basis)
        row_vec = pfb.btran(np.eye(1, m, r).ravel())
        pivoted = False
        for j in range(n_orig):
            if j in in_basis:
                continue
            coeff = float(np.dot(row_vec, A[:, j]))
            if abs(coeff) > tol:
                d = pfb.ftran(A[:, j])
                if abs(d[r]) > tol:
                    basis[r] = j
                    pfb.update(A, basis, r, d)
                    keep_rows.append(r)
                    pivoted = True
                    break
        if not pivoted:
            # Redundant zero row; will be dropped
            pass

    return basis, keep_rows


def solve_revised_simplex(
    c: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    max_iter: int = 5000,
    tol: float = 1e-9,
    use_eta_updates: bool = True,
    refactor_interval: int = 25,
    eligible_mask_fn: Optional[EligibleMaskFn] = None,
) -> SimplexResult:
    """Solve:  min c^T x   s.t.   A x = b,  x >= 0   via Two-Phase Revised Simplex."""
    t0 = time.perf_counter()

    A = np.array(A, dtype=float, copy=True)
    b = np.array(b, dtype=float, copy=True)
    c = np.array(c, dtype=float, copy=True)

    m, n = A.shape
    if b.shape != (m,) or c.shape != (n,):
        raise ValueError("Incompatible shapes for c, A, b.")

    # Flip rows with negative RHS so b >= 0
    neg_rows = b < 0.0
    A[neg_rows] *= -1.0
    b[neg_rows] *= -1.0

    # --- Phase I: add artificial variables [A | I] and minimize sum(artificials) ---
    A_p1 = np.hstack([A, np.eye(m, dtype=float)])
    c_p1 = np.zeros(n + m, dtype=float)
    c_p1[n:] = 1.0
    basis = list(range(n, n + m))

    pfb = ProductFormBasis(m=m, use_eta_updates=use_eta_updates, refactor_interval=refactor_interval)
    p1_status, x_p1, basis, p1_iters, p1_msg = _run_simplex_phase(
        A_p1, b, c_p1, basis, pfb, max_iter=max_iter, tol=tol
    )

    p1_obj = float(np.dot(c_p1, x_p1))
    if p1_status != "optimal" or p1_obj > 1e-6:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return SimplexResult(
            status="infeasible",
            x=None,
            obj=float("inf"),
            iterations=p1_iters,
            phase1_iterations=p1_iters,
            basis=basis,
            eta_refactorizations=pfb.refactorizations,
            elapsed_ms=elapsed,
            message=f"Phase I infeasible (artificial sum={p1_obj:.3e}). {p1_msg}",
        )

    # Remove artificial variables from the basis (and drop any redundant rows)
    basis, keep_rows = _remove_artificials(A_p1, basis, pfb, n_orig=n, tol=1e-8)
    if len(keep_rows) < m:
        A_p2 = A[keep_rows, :]
        b_p2 = b[keep_rows]
        basis_p2 = [basis[r] for r in keep_rows]
        pfb = ProductFormBasis(
            m=len(keep_rows),
            use_eta_updates=use_eta_updates,
            refactor_interval=refactor_interval,
        )
        pfb.refactorize(A_p2, basis_p2)
    else:
        A_p2 = A
        b_p2 = b
        basis_p2 = basis
        pfb.refactorize(A_p2, basis_p2)

    # --- Phase II: minimize original objective c^T x ---
    p2_status, x_p2, basis_p2, p2_iters, p2_msg = _run_simplex_phase(
        A_p2,
        b_p2,
        c,
        basis_p2,
        pfb,
        max_iter=max_iter,
        tol=tol,
        eligible_mask_fn=eligible_mask_fn,
    )

    elapsed = (time.perf_counter() - t0) * 1000.0
    obj = float(np.dot(c, x_p2))
    return SimplexResult(
        status=p2_status,
        x=x_p2,
        obj=obj,
        iterations=p1_iters + p2_iters,
        phase1_iterations=p1_iters,
        basis=basis_p2,
        eta_refactorizations=pfb.refactorizations,
        elapsed_ms=elapsed,
        message=p2_msg,
    )
