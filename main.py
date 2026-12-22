"""CLI entry point for the Portfolio Optimization Engine."""

from __future__ import annotations

import argparse

from src.data import (
    CANDIDATE_POOL,
    compute_statistics,
    fetch_price_data,
    generate_synthetic_market_data,
)
from src.optimizer import PortfolioReport, run_optimization
from src.plots import save_report_charts


def print_report(report: PortfolioReport, n_pool: int) -> None:
    """Print a clean terminal summary of the optimization and benchmarks."""
    print("=" * 74)
    print("  PORTFOLIO OPTIMIZATION  |  Revised Simplex (Wolfe QP) + PCA + Heap")
    print("=" * 74)
    print(f" Candidate Pool Size    : {n_pool} assets -> Selected {len(report.selection.assets)}")
    print(f" Subsets Evaluated      : {report.selection.candidates_evaluated}")
    print(f" Budget                 : Rs {report.budget:>12,.2f}")
    print(f" Target Return          : {report.target_return*100:>11.2f}%")
    print(f" Achieved Return        : {report.achieved_return*100:>11.2f}%  "
          f"({'MET' if report.meets_target else 'NOT MET'})")
    if report.max_risk is not None:
        print(f" Max Risk Budget (Vol)  : {report.max_risk*100:>11.2f}%")
    print(f" Achieved Volatility    : {report.achieved_volatility*100:>11.2f}%  "
          f"({'WITHIN RISK' if report.meets_risk_budget else 'EXCEEDS RISK'})")
    print(f" Portfolio Variance     : {report.achieved_variance:>12.6f}")
    print(f" Sharpe Ratio           : {report.sharpe_ratio:>12.4f}")
    print(f" Leftover Cash (Shares) : Rs {report.leftover_cash:>12,.2f}")
    print(f" Feasible Return Range  : [{report.feasible_return_range[0]*100:.2f}%, "
          f"{report.feasible_return_range[1]*100:.2f}%]")
    print("-" * 74)
    print(" PCA Factor Risk Model:")
    cum_kept = report.pca.cumulative_variance_ratio[report.pca.n_components - 1] * 100.0
    print(f"   Components Retained  : {report.pca.n_components} / {n_pool} "
          f"({cum_kept:.1f}% variance explained)")
    print(f"   Covariance Cond. #   : {report.pca.cond_sample:,.1f} (sample)  ->  "
          f"{report.pca.cond_pca:,.1f} (PCA denoised)")
    print("-" * 74)
    print(" Solver Parity & Performance:")
    print(f"   Wolfe QP (Eta-Form)  : {report.wolfe.status} | "
          f"iters={report.wolfe.iterations} | "
          f"refactors={report.wolfe.eta_refactorizations} | "
          f"{report.wolfe.elapsed_ms:.2f} ms | "
          f"KKT res={report.wolfe.kkt_residual:.2e}")
    if report.wolfe_naive is not None:
        print(f"   Wolfe QP (Naive Inv) : {report.wolfe_naive.status} | "
              f"iters={report.wolfe_naive.iterations} | "
              f"refactors={report.wolfe_naive.eta_refactorizations} | "
              f"{report.wolfe_naive.elapsed_ms:.2f} ms")
    print(f"   vs SciPy SLSQP       : max |dw| = {report.scipy_cmp.max_weight_diff:.2e} | "
          f"|dVar| = {report.scipy_cmp.variance_diff:.2e}")
    print("=" * 74)
    print(f"{'Asset':20s} {'Weight':>8s} {'Target (Rs)':>12s} {'Shares':>7s} "
          f"{'Return':>8s} {'Vol':>8s}")
    print("-" * 74)
    for row in report.allocations:
        print(f"{row.asset:20s} {row.weight*100:>7.2f}% {row.target_amount:>12,.2f} "
              f"{row.shares:>7d} {row.expected_return*100:>7.2f}% {row.volatility*100:>7.2f}%")
    print("-" * 74)
    total_w = sum(r.weight for r in report.allocations) * 100.0
    total_t = sum(r.target_amount for r in report.allocations)
    total_s = sum(r.shares for r in report.allocations)
    print(f"{'TOTAL':20s} {total_w:>7.2f}% {total_t:>12,.2f} {total_s:>7d}")
    print("=" * 74)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Portfolio Optimization with Revised Simplex (Wolfe QP), PCA, and Subset Selection."
    )
    parser.add_argument("--budget", type=float, default=100000.0, help="Total investment budget (Rs)")
    parser.add_argument("--target-return", type=float, default=0.18, help="Min annual return (e.g. 0.18 = 18%)")
    parser.add_argument("--max-risk", type=float, default=0.22, help="Max annual volatility budget (e.g. 0.22 = 22%)")
    parser.add_argument("--max-weight", type=float, default=0.25, help="Max weight per asset (e.g. 0.25 = 25%)")
    parser.add_argument("--top-k", type=int, default=12, help="Number of assets selected from the pool")
    parser.add_argument("--risk-free", type=float, default=0.065, help="Annual risk-free rate")
    parser.add_argument("--period", type=str, default="12mo", help="yfinance lookback period (e.g. 12mo, 2y)")
    parser.add_argument("--pca-components", type=int, default=None, help="Fixed number of PCA factors (auto if omitted)")
    parser.add_argument("--refresh", action="store_true", help="Force re-downloading market data")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic correlated data (offline demo)")
    parser.add_argument("--no-plots", action="store_true", help="Skip saving charts to outputs/")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.synthetic:
        print("Using synthetic correlated market data (45 assets, offline demo mode)...")
        prices = generate_synthetic_market_data(CANDIDATE_POOL, n_days=252, seed=42)
    else:
        print(f"Loading market data for {len(CANDIDATE_POOL)} assets (period={args.period})...")
        prices = fetch_price_data(
            CANDIDATE_POOL, period=args.period, force_refresh=args.refresh
        )

    stats = compute_statistics(prices)
    report = run_optimization(
        stats=stats,
        budget=args.budget,
        target_return=args.target_return,
        max_risk=args.max_risk,
        max_weight=args.max_weight,
        top_k=args.top_k,
        risk_free_rate=args.risk_free,
        pca_components=args.pca_components,
    )

    print_report(report, n_pool=len(stats.assets))

    if not args.no_plots:
        chart_path = save_report_charts(report, stats, output_dir="outputs")
        print(f"\nCharts saved to: {chart_path}")


if __name__ == "__main__":
    main()
