"""Simple zero-dependency Tkinter GUI for the Portfolio Optimization Engine.

Run with:
    python gui.py
"""

from __future__ import annotations

import os
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from src.data import (
    CANDIDATE_POOL,
    compute_statistics,
    fetch_price_data,
    generate_synthetic_market_data,
)
from src.optimizer import PortfolioReport, run_optimization
from src.plots import save_report_charts


class PortfolioGUI(tk.Tk):
    """Desktop input form and results viewer backed by `src/`."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Portfolio Optimization — Revised Simplex (Wolfe QP) + PCA")
        self.geometry("1040x620")
        self.minsize(920, 560)

        self.last_chart_path: Path | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root_frame = ttk.Frame(self, padding=14)
        root_frame.pack(fill=tk.BOTH, expand=True)

        # Left Panel — Inputs
        input_frame = ttk.LabelFrame(root_frame, text="Portfolio Inputs", padding=12)
        input_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 12))

        self.budget_var = tk.StringVar(value="100000")
        self.target_var = tk.StringVar(value="18.0")
        self.max_risk_var = tk.StringVar(value="22.0")
        self.max_weight_var = tk.StringVar(value="25.0")
        self.top_k_var = tk.StringVar(value="12")
        self.rf_var = tk.StringVar(value="6.5")
        self.period_var = tk.StringVar(value="12mo")
        self.synthetic_var = tk.BooleanVar(value=True)
        self.refresh_var = tk.BooleanVar(value=False)

        fields = [
            ("Budget (Rs):", self.budget_var),
            ("Target Return (%):", self.target_var),
            ("Max Risk / Vol (%):", self.max_risk_var),
            ("Max Weight / Asset (%):", self.max_weight_var),
            ("Assets to Select (Top K):", self.top_k_var),
            ("Risk-Free Rate (%):", self.rf_var),
        ]

        for row, (label, var) in enumerate(fields):
            ttk.Label(input_frame, text=label).grid(
                row=row, column=0, sticky=tk.W, pady=5, padx=(0, 10)
            )
            if var is self.top_k_var:
                widget = ttk.Spinbox(
                    input_frame, from_=2, to=len(CANDIDATE_POOL), textvariable=var, width=14
                )
            else:
                widget = ttk.Entry(input_frame, textvariable=var, width=16)
            widget.grid(row=row, column=1, sticky=tk.E, pady=5)

        row_idx = len(fields)
        ttk.Label(input_frame, text="Lookback Period:").grid(
            row=row_idx, column=0, sticky=tk.W, pady=5, padx=(0, 10)
        )
        period_box = ttk.Combobox(
            input_frame,
            textvariable=self.period_var,
            values=("6mo", "12mo", "2y", "5y"),
            state="readonly",
            width=13,
        )
        period_box.grid(row=row_idx, column=1, sticky=tk.E, pady=5)

        row_idx += 1
        ttk.Checkbutton(
            input_frame,
            text="Use synthetic data (offline demo)",
            variable=self.synthetic_var,
        ).grid(row=row_idx, column=0, columnspan=2, sticky=tk.W, pady=(12, 2))

        row_idx += 1
        ttk.Checkbutton(
            input_frame,
            text="Force refresh market data cache",
            variable=self.refresh_var,
        ).grid(row=row_idx, column=0, columnspan=2, sticky=tk.W, pady=2)

        row_idx += 1
        self.run_btn = ttk.Button(
            input_frame, text="Run Optimization", command=self._start_optimization
        )
        self.run_btn.grid(row=row_idx, column=0, columnspan=2, sticky=tk.EW, pady=(18, 6))

        row_idx += 1
        self.chart_btn = ttk.Button(
            input_frame,
            text="Open Saved Dashboard Chart",
            command=self._open_chart,
            state=tk.DISABLED,
        )
        self.chart_btn.grid(row=row_idx, column=0, columnspan=2, sticky=tk.EW, pady=4)

        row_idx += 1
        hint = ttk.Label(
            input_frame,
            text=f"Pool: {len(CANDIDATE_POOL)} NSE stocks + Gold\n"
                 "Solver: Revised Simplex (Wolfe QP)\n"
                 "ML: SVD PCA Factor Risk\n"
                 "DSA: Heap + 1-Swap + Eta-Matrix",
            justify=tk.LEFT,
            foreground="#555555",
        )
        hint.grid(row=row_idx, column=0, columnspan=2, sticky=tk.W, pady=(18, 0))

        # Right Panel — Summary & Allocation Table
        right_frame = ttk.Frame(root_frame)
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        summary_frame = ttk.LabelFrame(right_frame, text="Optimization Summary", padding=10)
        summary_frame.pack(fill=tk.X, pady=(0, 10))

        self.summary_text = tk.Text(
            summary_frame,
            height=9,
            wrap=tk.NONE,
            font=("Consolas", 9),
            state=tk.DISABLED,
            relief=tk.FLAT,
            background="#F6F8FA",
        )
        self.summary_text.pack(fill=tk.X)

        table_frame = ttk.LabelFrame(right_frame, text="Optimal Whole-Share Allocation", padding=10)
        table_frame.pack(fill=tk.BOTH, expand=True)

        columns = ("asset", "weight", "target", "price", "shares", "ret", "vol")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings", height=12)
        headings = {
            "asset": ("Asset", 160, tk.W),
            "weight": ("Weight %", 80, tk.E),
            "target": ("Target (Rs)", 100, tk.E),
            "price": ("Price (Rs)", 90, tk.E),
            "shares": ("Shares", 65, tk.E),
            "ret": ("Return %", 80, tk.E),
            "vol": ("Vol %", 75, tk.E),
        }
        for col, (text, width, anchor) in headings.items():
            self.tree.heading(col, text=text)
            self.tree.column(col, width=width, anchor=anchor)

        scrollbar = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Status Bar
        self.status_var = tk.StringVar(value="Ready. Adjust inputs and click Run Optimization.")
        status_bar = ttk.Label(self, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W, padding=(8, 4))
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def _parse_inputs(self) -> dict:
        budget = float(self.budget_var.get())
        target_return = float(self.target_var.get()) / 100.0
        max_risk = float(self.max_risk_var.get()) / 100.0
        max_weight = float(self.max_weight_var.get()) / 100.0
        top_k = int(self.top_k_var.get())
        risk_free = float(self.rf_var.get()) / 100.0

        if budget <= 0:
            raise ValueError("Budget must be greater than 0.")
        if not (0.0 < max_weight <= 1.0):
            raise ValueError("Max weight per asset must be between 1% and 100%.")
        if not (2 <= top_k <= len(CANDIDATE_POOL)):
            raise ValueError(f"Top K must be between 2 and {len(CANDIDATE_POOL)}.")
        if max_risk <= 0:
            raise ValueError("Max risk (volatility) must be greater than 0%.")

        return {
            "budget": budget,
            "target_return": target_return,
            "max_risk": max_risk,
            "max_weight": max_weight,
            "top_k": top_k,
            "risk_free": risk_free,
            "period": self.period_var.get(),
            "synthetic": self.synthetic_var.get(),
            "refresh": self.refresh_var.get(),
        }

    def _start_optimization(self) -> None:
        try:
            params = self._parse_inputs()
        except ValueError as exc:
            messagebox.showerror("Invalid Input", str(exc))
            return

        self.run_btn.config(state=tk.DISABLED)
        self.chart_btn.config(state=tk.DISABLED)
        self.status_var.set("Running PCA + Heap Selector + Wolfe QP (Revised Simplex)...")

        thread = threading.Thread(target=self._run_worker, args=(params,), daemon=True)
        thread.start()

    def _run_worker(self, params: dict) -> None:
        try:
            if params["synthetic"]:
                prices = generate_synthetic_market_data(CANDIDATE_POOL, n_days=252, seed=42)
            else:
                prices = fetch_price_data(
                    CANDIDATE_POOL, period=params["period"], force_refresh=params["refresh"]
                )

            stats = compute_statistics(prices)
            report = run_optimization(
                stats=stats,
                budget=params["budget"],
                target_return=params["target_return"],
                max_risk=params["max_risk"],
                max_weight=params["max_weight"],
                top_k=params["top_k"],
                risk_free_rate=params["risk_free"],
                benchmark_naive=True,
            )
            chart_path = save_report_charts(report, stats, output_dir="outputs")
            self.after(0, self._on_success, report, len(stats.assets), chart_path)
        except Exception as exc:
            self.after(0, self._on_error, str(exc))

    def _on_success(self, report: PortfolioReport, n_pool: int, chart_path: Path) -> None:
        self.last_chart_path = chart_path
        self.run_btn.config(state=tk.NORMAL)
        self.chart_btn.config(state=tk.NORMAL)

        target_flag = "MET" if report.meets_target else "NOT MET"
        risk_flag = "WITHIN RISK" if report.meets_risk_budget else "EXCEEDS RISK"
        cum_kept = report.pca.cumulative_variance_ratio[report.pca.n_components - 1] * 100.0

        summary = "\n".join([
            f" Pool -> Selected   : {n_pool} -> {len(report.selection.assets)} assets "
            f"({report.selection.candidates_evaluated} subsets evaluated)",
            f" Target / Achieved  : {report.target_return*100:.2f}% / "
            f"{report.achieved_return*100:.2f}%  ({target_flag})",
            f" Max Risk / Vol     : {report.max_risk*100:.2f}% / "
            f"{report.achieved_volatility*100:.2f}%  ({risk_flag})",
            f" Sharpe Ratio       : {report.sharpe_ratio:.4f}    |    "
            f"Leftover Cash: Rs {report.leftover_cash:,.2f}",
            f" Feasible Range     : [{report.feasible_return_range[0]*100:.2f}%, "
            f"{report.feasible_return_range[1]*100:.2f}%]",
            f" PCA Risk Model     : {report.pca.n_components}/{n_pool} factors "
            f"({cum_kept:.1f}% var) | cond {report.pca.cond_sample:.1f} -> {report.pca.cond_pca:.1f}",
            f" Wolfe QP (Eta)     : {report.wolfe.status} | iters={report.wolfe.iterations} | "
            f"refactors={report.wolfe.eta_refactorizations} | {report.wolfe.elapsed_ms:.2f} ms | "
            f"KKT={report.wolfe.kkt_residual:.1e}",
            f" vs SciPy SLSQP     : max |dw|={report.scipy_cmp.max_weight_diff:.2e} | "
            f"|dVar|={report.scipy_cmp.variance_diff:.2e}",
        ])

        self.summary_text.config(state=tk.NORMAL)
        self.summary_text.delete("1.0", tk.END)
        self.summary_text.insert(tk.END, summary)
        self.summary_text.config(state=tk.DISABLED)

        for item in self.tree.get_children():
            self.tree.delete(item)
        for row in report.allocations:
            self.tree.insert(
                "",
                tk.END,
                values=(
                    row.asset,
                    f"{row.weight*100:.2f}%",
                    f"{row.target_amount:,.2f}",
                    f"{row.price:,.2f}",
                    row.shares,
                    f"{row.expected_return*100:.2f}%",
                    f"{row.volatility*100:.2f}%",
                ),
            )

        self.status_var.set(f"Done! Chart saved to {chart_path}")

    def _on_error(self, message: str) -> None:
        self.run_btn.config(state=tk.NORMAL)
        self.status_var.set("Optimization failed. See error message.")
        messagebox.showerror("Optimization Error", message)

    def _open_chart(self) -> None:
        if self.last_chart_path and self.last_chart_path.exists():
            if os.name == "nt":
                os.startfile(self.last_chart_path)  # type: ignore[attr-defined]
            else:
                messagebox.showinfo("Saved Chart", f"Chart saved at:\n{self.last_chart_path.resolve()}")


if __name__ == "__main__":
    app = PortfolioGUI()
    app.mainloop()
