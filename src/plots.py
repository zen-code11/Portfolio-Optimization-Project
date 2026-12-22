"""Visualization module: Allocation, Risk-Return, Efficient Frontier, and PCA Scree plot."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from .data import MarketStats
from .optimizer import PortfolioReport, compute_efficient_frontier


def build_report_figure(
    report: PortfolioReport,
    stats: MarketStats,
    figsize: tuple[float, float] = (15, 11),
) -> plt.Figure:
    """Build the 2x2 summary dashboard matplotlib Figure (reused by CLI and GUI)."""
    active_names = [row.asset for row in report.allocations]
    active_w = [row.weight for row in report.allocations]
    active_ret = [row.expected_return * 100.0 for row in report.allocations]
    active_vol = [row.volatility * 100.0 for row in report.allocations]
    colors = plt.cm.tab20(np.linspace(0, 0.9, max(len(active_names), 1)))

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle(
        f"Minimum-Risk Portfolio — Revised Simplex (Wolfe QP) + PCA  "
        f"|  Risk: {report.achieved_volatility*100:.2f}% ({report.risk_explanation.risk_label})",
        fontsize=13,
        fontweight="bold",
    )

    # 1. Optimal Weight Allocation (horizontal bar — readable even with 12+ stocks)
    ax1 = axes[0, 0]
    y_pos = np.arange(len(active_names))[::-1]
    bars = ax1.barh(y_pos, [w * 100.0 for w in active_w], color=colors, edgecolor="white")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(active_names, fontsize=9)
    ax1.set_xlabel("Weight (%)")
    ax1.set_title("Optimal Weight Allocation (Selected Subset)", fontweight="bold")
    ax1.grid(True, axis="x", alpha=0.3)
    for bar, row in zip(bars, report.allocations):
        ax1.text(
            bar.get_width() + 0.3,
            bar.get_y() + bar.get_height() / 2,
            f"{row.weight*100:.1f}% (Rs {row.target_amount:,.0f})",
            va="center",
            fontsize=8,
        )
    ax1.set_xlim(0, max(w * 100.0 for w in active_w) * 1.38)

    # 2. Risk vs Return Scatter (Full Pool vs Selected vs Optimal)
    ax2 = axes[0, 1]
    all_v = stats.ann_volatility * 100.0
    all_r = stats.expected_returns * 100.0
    ax2.scatter(all_v, all_r, c="lightgray", s=45, zorder=2, label=f"Full Pool ({len(stats.assets)})")
    ax2.scatter(
        active_vol,
        active_ret,
        c=colors,
        s=95,
        edgecolors="black",
        linewidths=0.6,
        zorder=3,
        label="In Portfolio",
    )
    ax2.scatter(
        report.achieved_volatility * 100.0,
        report.achieved_return * 100.0,
        marker="*",
        s=320,
        c="gold",
        edgecolors="black",
        zorder=5,
        label="Optimal Portfolio",
    )
    ax2.axhline(
        report.target_return * 100.0,
        color="crimson",
        linestyle="--",
        lw=1.1,
        label=f"Target Return ({report.target_return*100:.1f}%)",
    )
    ax2.set_xlabel("Annualised Volatility / Risk (%)")
    ax2.set_ylabel("Expected Return (%)")
    ax2.set_title("Risk vs Return (Solver Minimized Risk)", fontweight="bold")
    ax2.legend(fontsize=8, loc="best")
    ax2.grid(True, alpha=0.3)

    # 3. Efficient Frontier (swept via Wolfe QP)
    ax3 = axes[1, 0]
    sub_idx = report.selection.indices
    sub_r = stats.expected_returns[sub_idx]
    sub_cov = report.pca.cov_pca[np.ix_(sub_idx, sub_idx)]
    ef_vols, ef_rets = compute_efficient_frontier(
        sub_cov, sub_r, max_weight=report.max_weight, n_points=18
    )
    if len(ef_vols) > 0:
        ax3.plot(ef_vols * 100.0, ef_rets * 100.0, "o-", color="#2E86AB", lw=2, markersize=4, label="Efficient Frontier")
    ax3.scatter(
        report.achieved_volatility * 100.0,
        report.achieved_return * 100.0,
        marker="*",
        s=300,
        c="gold",
        edgecolors="black",
        zorder=5,
        label=f"Chosen (Sharpe {report.sharpe_ratio:.2f})",
    )
    ax3.axhline(report.target_return * 100.0, color="crimson", linestyle="--", lw=1, alpha=0.8)
    ax3.set_xlabel("Portfolio Volatility / Risk (%)")
    ax3.set_ylabel("Expected Return (%)")
    ax3.set_title("Efficient Frontier (Min-Risk Curve)", fontweight="bold")
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    # 4. PCA Explained Variance (Scree Plot)
    ax4 = axes[1, 1]
    n_show = min(15, len(report.pca.explained_variance_ratio))
    pcs = np.arange(1, n_show + 1)
    ind_var = report.pca.explained_variance_ratio[:n_show] * 100.0
    cum_var = report.pca.cumulative_variance_ratio[:n_show] * 100.0

    ax4.bar(pcs, ind_var, color="#55A868", alpha=0.75, label="Individual (%)")
    ax4.plot(pcs, cum_var, "o-", color="#C44E52", lw=2, label="Cumulative (%)")
    ax4.axvline(
        report.pca.n_components,
        color="black",
        linestyle=":",
        lw=1.5,
        label=f"Retained k = {report.pca.n_components}",
    )
    ax4.set_xlabel("Principal Component")
    ax4.set_ylabel("Explained Variance (%)")
    ax4.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax4.set_title(
        f"PCA Factor Risk Model (cond: {report.pca.cond_sample:.0f} -> {report.pca.cond_pca:.0f})",
        fontweight="bold",
    )
    ax4.set_xticks(pcs)
    ax4.legend(fontsize=8, loc="center right")
    ax4.grid(True, axis="y", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def save_report_charts(
    report: PortfolioReport,
    stats: MarketStats,
    output_dir: Path | str = "outputs",
) -> Path:
    """Generate and save a 2x2 summary dashboard to `outputs/portfolio_dashboard.png`."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    save_file = out_path / "portfolio_dashboard.png"

    fig = build_report_figure(report, stats)
    fig.savefig(save_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_file
