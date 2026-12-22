"""PCA Factor Risk Model for denoising large-scale covariance matrices."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .data import TRADING_DAYS_PER_YEAR


@dataclass
class PCARiskResult:
    """Outputs of the PCA factor covariance decomposition."""

    cov_pca: np.ndarray  # denoised PSD covariance: L @ L.T + diag(d)
    cov_sample: np.ndarray  # original annualized sample covariance
    n_components: int
    explained_variance_ratio: np.ndarray  # all components
    cumulative_variance_ratio: np.ndarray  # all components
    factor_loadings: np.ndarray  # shape (n_assets, n_components)
    specific_variance: np.ndarray  # idiosyncratic diagonal variance d
    cond_sample: float
    cond_pca: float


def fit_pca_covariance(
    daily_returns: pd.DataFrame | np.ndarray,
    n_components: Optional[int] = None,
    variance_threshold: float = 0.85,
    min_specific_var: float = 1e-8,
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> PCARiskResult:
    """Estimate a denoised covariance matrix using SVD-based PCA.

    Decomposes the sample covariance as:
        Sigma_pca = L @ L.T + diag(d)
    where L contains the top-k principal factor loadings and d holds the
    clamped idiosyncratic (residual) variances. This guarantees symmetry and
    strict positive definiteness even when n_assets approaches or exceeds n_days.
    """
    R = np.asarray(daily_returns, dtype=float)
    if R.ndim != 2 or R.shape[0] < 2 or R.shape[1] < 2:
        raise ValueError("daily_returns must be a 2D array with at least 2 rows and 2 columns.")

    t_obs, n_assets = R.shape
    R_centered = R - R.mean(axis=0, keepdims=True)

    # SVD avoids explicitly forming the covariance matrix for numerical precision
    _, singular_values, vt = np.linalg.svd(R_centered, full_matrices=False)
    ann_eigenvalues = (singular_values ** 2) / (t_obs - 1) * trading_days
    total_var = float(np.sum(ann_eigenvalues))

    if total_var <= 0.0:
        raise ValueError("Zero variance in returns; PCA cannot be computed.")

    explained_ratio = ann_eigenvalues / total_var
    cumulative_ratio = np.cumsum(explained_ratio)

    if n_components is None:
        k = int(np.searchsorted(cumulative_ratio, variance_threshold) + 1)
        k = max(1, min(k, len(ann_eigenvalues)))
    else:
        if n_components < 1:
            raise ValueError("n_components must be >= 1.")
        k = min(int(n_components), len(ann_eigenvalues))

    # Full annualized sample covariance for comparison
    cov_sample = (R_centered.T @ R_centered) / (t_obs - 1) * trading_days
    cov_sample = 0.5 * (cov_sample + cov_sample.T)

    # Top-k factor loadings: L = V_k * sqrt(lambda_k)
    v_k = vt[:k, :].T  # shape (n_assets, k)
    loadings = v_k * np.sqrt(np.maximum(ann_eigenvalues[:k], 0.0))

    cov_sys = loadings @ loadings.T
    specific_var = np.maximum(np.diag(cov_sample) - np.diag(cov_sys), min_specific_var)

    cov_pca = cov_sys + np.diag(specific_var)
    cov_pca = 0.5 * (cov_pca + cov_pca.T)

    cond_sample = float(np.linalg.cond(cov_sample))
    cond_pca = float(np.linalg.cond(cov_pca))

    return PCARiskResult(
        cov_pca=cov_pca,
        cov_sample=cov_sample,
        n_components=k,
        explained_variance_ratio=explained_ratio,
        cumulative_variance_ratio=cumulative_ratio,
        factor_loadings=loadings,
        specific_variance=specific_var,
        cond_sample=cond_sample,
        cond_pca=cond_pca,
    )
