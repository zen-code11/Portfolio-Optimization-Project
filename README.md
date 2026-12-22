# Portfolio Optimization (Revised Simplex + Wolfe QP + PCA + Heap Selector)

An Operations Research, Algorithms (DSA), and ML-backed portfolio optimization engine that automatically selects the best combination of stocks from a **45-asset NSE pool + Gold ETF (`GOLDBEES.NS`)** to **minimize portfolio risk** while meeting your target return.

> **Why you don't enter a "Max Risk" input:** Minimizing risk ($w^\top \Sigma w$) is the solver's *job*. You only provide your **Budget**, **Target Return**, and **Max Weight per Asset**—the Revised Simplex (Wolfe QP) solver finds the lowest possible volatility and explains what that risk means in plain English (in ₹ terms and diversification benefit).

---

## Visual Results

### 1. Portfolio Dashboard (Allocation, Risk–Return, Efficient Frontier & PCA Scree Plot)
![Portfolio Optimization Dashboard](outputs/portfolio_dashboard.png)

### 2. Solver Scaling Benchmark (Eta-Matrix Product-Form vs Naive Full Inverse)
![Solver Scaling Benchmark](outputs/solver_benchmark.png)

---

## How Every Algorithm Works

### 1. Two-Phase Revised Simplex LP Solver ([src/simplex.py](src/simplex.py))
Solves standard-form linear programs:

$$\min_x \; c^\top x \quad \text{s.t.} \quad A x = b, \; x \ge 0$$

- **Why Revised Simplex (instead of full tableau)?** Instead of updating the entire $m \times n$ tableau on every pivot, it only maintains the $m \times m$ basis inverse $B^{-1}$ and computes what is needed on demand:
  1. Basic solution: $x_B = B^{-1} b$ (**FTRAN**)
  2. Dual multipliers: $y^\top = c_B^\top B^{-1}$ (**BTRAN**)
  3. Reduced costs: $r_j = c_j - y^\top A_j$ to pick an entering variable with $r_j < 0$
  4. Pivot direction: $d = B^{-1} A_q$ (**FTRAN**) and minimum ratio test $\min \{ x_{B,i} / d_i : d_i > 0 \}$
- **Phase I:** Adds artificial variables $[A \mid I]$ and minimizes their sum to find an initial basic feasible solution (or detect infeasibility immediately).
- **Cleanup & Phase II:** Pivots out any degenerate artificial variables (dropping redundant rows) and minimizes the true objective $c^\top x$.
- **Anti-cycling:** Uses Dantzig's steepest reduced-cost rule normally and automatically switches to **Bland's rule** (smallest index) when stalled, preventing infinite cycling on degenerate LPs.

### 2. Eta-Matrix / Product-Form Basis Update ([src/simplex.py](src/simplex.py))
Recomputing `np.linalg.inv(B)` from scratch every pivot costs $O(m^3)$. Instead, `ProductFormBasis` stores a base inverse $B_0^{-1}$ plus a **stack of sparse `EtaVector` objects**:

- When column $r$ of $B$ is replaced by $a_q$ (with $d = B^{-1} a_q$), the updated basis inverse satisfies $B_{\text{new}}^{-1} = E^{-1} B^{-1}$, where $E^{-1}$ differs from the identity matrix **only in column $r$**:
  $$\eta_i = -\frac{d_i}{d_r} \; (i \neq r), \qquad \eta_r = \frac{1}{d_r}$$
- Storing only the nonzero entries of each $\eta$ turns every pivot update into a cheap append instead of a full $O(m^3)$ matrix inversion.
- Every `refactor_interval = 25` pivots, the stack is cleared and $B^{-1}$ is freshly refactorized from the current basis columns to prevent floating-point drift.

### 3. Wolfe's Algorithm for Markowitz QP ([src/wolfe_qp.py](src/wolfe_qp.py))
Standard Revised Simplex solves **Linear Programs**, while the README objective is **Quadratic**:

$$\min_w \; w^\top \Sigma_{\text{PCA}} w \quad \text{s.t.} \quad \sum w_i = 1, \quad r^\top w \ge T, \quad 0 \le w_i \le w_{\max}$$

Setting $Q = 2 \Sigma_{\text{PCA}}$, the **KKT optimality conditions** are **linear** in primal weights $w$, slacks $s$, and dual multipliers $(\mu, \lambda^+, \lambda^-, v)$:

1. **Primal feasibility:** $E w = e$, $G w + s = h$, $w, s \ge 0$
2. **Stationarity:** $Q w + G^\top \mu + E^\top (\lambda^+ - \lambda^-) - v = 0$
3. **Complementary slackness:** $w_i v_i = 0$ and $s_j \mu_j = 0$

**How Wolfe's algorithm solves it using Revised Simplex:**
- **Phase I** finds a primal-feasible basic solution $(w^{(0)}, s^{(0)})$ using Revised Simplex.
- **Phase II** introduces artificial variables $z_i \ge 0$ with signs chosen so $z^{(0)} = |Q w^{(0)}| \ge 0$ (starting with $\mu = \lambda^\pm = v = 0$, which trivially satisfies complementary slackness). It then runs the **exact same `_run_simplex_phase` engine** to minimize $\sum z_i$ under the **restricted basis entry rule**: $w_i$ cannot enter if $v_i$ is in the basis (and vice versa), and $s_j$ cannot enter if $\mu_j$ is in the basis (and vice versa).
- Because $Q$ is positive definite (guaranteed by PCA denoising), driving $\sum z_i \to 0$ converges to the **exact global minimum**.

### 4. PCA Factor Risk Model ([src/pca_risk.py](src/pca_risk.py))
For larger universes, the raw sample covariance matrix is noisy and poorly conditioned. Using pure-NumPy **Singular Value Decomposition (SVD)** on centered daily returns $R_c = U S V^\top$:

- Factor variances: $\lambda_k = \frac{S_k^2}{T - 1} \times 252$
- Retains the smallest $k$ components explaining at least **85%** of total variance.
- Builds factor loadings $L = V_k \sqrt{\lambda_k}$ and reconstructs:
  $$\Sigma_{\text{PCA}} = L L^\top + \operatorname{diag}(d), \qquad d_i = \max\big((\Sigma_{\text{sample}})_{ii} - (L L^\top)_{ii},\; 10^{-8}\big)$$
- This preserves total individual variance while filtering out noisy cross-correlations and guaranteeing strict **positive definiteness** for Wolfe's QP.

### 5. Max-Heap + 1-Swap Subset Selector ([src/selector.py](src/selector.py))
Rather than forcing a user to hand-pick tickers:
1. **Max-Heap Ranking (`heapq`):** Scores all 45 assets by risk-adjusted return (Sharpe with a penalty if individual volatility exceeds `max_risk`) and pops the top candidates in $O(N \log N)$.
2. **Feasibility Guard:** Locks `Gold` by default and verifies whether the chosen `top_k` subset can mathematically reach `target_return` under `max_weight`; if not, swaps in higher-return candidates.
3. **1-Swap Local Search:** Tests replacing each unlocked asset with the next-best unselected candidates from the heap, calling **Wolfe QP** to accept any swap that reduces portfolio volatility while still meeting `target_return`.

---

## Results (`python main.py --synthetic`, 45-Asset Pool, 252 Trading Days)

### Portfolio Summary

| Metric | Value | Status |
| :--- | :--- | :--- |
| Candidate Pool → Selected | `45 → 12` assets (`111` subsets evaluated) | — |
| Budget | `Rs 100,000.00` | — |
| Target Return / **Achieved Return** | `18.00%` / **`24.36%`** | **MET** |
| Max Risk Budget / **Achieved Volatility** | `22.00%` / **`9.06%`** | **WITHIN RISK** |
| Portfolio Variance | `0.008210` | — |
| Sharpe Ratio ($r_f = 6.5\%$) | **`1.9713`** | — |
| Leftover Cash (Whole Shares) | `Rs 13,508.16` | — |
| Feasible Return Range (Selected Subset) | `[16.64%, 43.53%]` | — |
| PCA Factors Retained | `21 / 45` (`85.1%` variance explained) | — |
| Covariance Condition Number | `121.0` (sample) → **`107.5`** (PCA denoised) | Improved |

### Optimal Whole-Share Allocation

| Asset | Weight (%) | Target (Rs) | Shares | Exp. Return (%) | Ann. Vol (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Gold | 24.98% | 24,983.90 | 5 | 10.54% | 19.03% |
| Asian Paints | 23.93% | 23,928.78 | 9 | 23.03% | 17.03% |
| Airtel | 13.16% | 13,159.06 | 17 | 20.39% | 16.51% |
| Power Grid | 10.27% | 10,265.04 | 3 | 59.60% | 25.94% |
| HCL Tech | 9.52% | 9,521.69 | 2 | 16.20% | 19.62% |
| Mahindra | 6.75% | 6,747.78 | 7 | 19.43% | 28.08% |
| Bajaj Auto | 6.17% | 6,167.83 | 1 | 46.69% | 35.82% |
| UltraTech Cement | 3.87% | 3,866.74 | 2 | 33.30% | 26.19% |
| Cipla | 1.36% | 1,359.18 | 0 | 29.19% | 28.57% |
| **TOTAL** | **100.00%** | **100,000.00** | **46** | — | — |

*(3 of the 12 selected assets received 0% weight from the QP minimum-variance optimum.)*

### Solver Parity & Scaling Benchmark

| Check | Result |
| :--- | :--- |
| Wolfe QP (Eta-Form) Status | `optimal` (`46` iters, `1` refactor, KKT residual **`0.00e+00`**) |
| Wolfe QP (Naive Full Inverse) | `optimal` (`46` iters, `45` refactors) |
| Parity vs `scipy.optimize.minimize` (SLSQP) | `max |Δw| = 1.79e-06`, **`|ΔVar| = 3.67e-13`** |
| Unit Tests (`pytest -v`) | **`6 / 6 passed`** |

| `k` (Assets) | Iterations | Eta Refactors | Naive Refactors | Eta Time (ms) | Naive Time (ms) | KKT Residual |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 6 | 23 | **1** | 22 | 3.69 | 2.55 | `0.0e+00` |
| 10 | 43 | **1** | 42 | 7.48 | 5.25 | `0.0e+00` |
| 14 | 55 | **2** | 54 | 10.34 | 6.53 | `0.0e+00` |
| 18 | 60 | **3** | 79 | 10.44 | 11.46 | `0.0e+00` |
| 22 | 89 | **3** | 88 | 14.78 | 10.73 | `0.0e+00` |

---

## Key Insights

1. **Exact From-Scratch QP Parity:** The custom Revised Simplex + Wolfe QP solver matches SciPy's SLSQP variance to **13 decimal places** (`3.67e-13`) with **`0.00e+00` KKT stationarity residual** across every benchmark size (`k = 6` to `22`).
2. **Diversification Power:** Even though the individual stocks carry **16.5%–35.8%** annualized volatility, combining them with low-correlation `Gold` (24.98% weight, hitting the cap) cuts overall portfolio volatility to **9.06%**—less than half the `22.00%` risk budget—while beating the `18.00%` return target (`24.36%`).
3. **Eta-Matrix vs Naive Inversion (Honest Performance Trade-off):** Product-form Eta updates dramatically reduce full matrix inversions (at `k = 22`: **3 refactors vs 88**, a **96.6% reduction**). For small `k` in pure Python, `np.linalg.inv` can still match or slightly beat Eta loops because NumPy calls compiled C/LAPACK internally while Python iterates over the Eta stack; Eta-form becomes clearly advantageous in larger sparse systems or compiled implementations.
4. **PCA Improves Numerical Conditioning:** Retaining 21 factors (85.1% variance) lowered the covariance condition number from `121.0` to `107.5` and guaranteed strict positive definiteness, keeping Wolfe's QP pivots numerically clean.
5. **Discrete Share Rounding Matters for Small Budgets:** With `Rs 100,000`, whole-share flooring left `Rs 13,508.16` uninvested (and `Cipla`'s `1.36%` target of `Rs 1,359` was below one share's price of `Rs 2,335`). Larger budgets naturally reduce tracking error from integer shares.

---

## Project Structure

```text
Portfolio-Optimization-Project/
├── src/
│   ├── data.py          # 45-asset NSE + Gold pool, yfinance batch cache, stats
│   ├── pca_risk.py      # SVD-based PCA factor risk model
│   ├── simplex.py       # Two-Phase Revised Simplex + Eta-Matrix data structure
│   ├── wolfe_qp.py      # Wolfe's QP algorithm on top of Revised Simplex
│   ├── selector.py      # Max-heap + 1-swap subset selector
│   ├── optimizer.py     # Pipeline, SciPy parity check, efficient frontier, shares
│   └── plots.py         # 2x2 dashboard saved to outputs/portfolio_dashboard.png
├── tests/
│   └── test_solver.py   # pytest unit & parity tests
├── outputs/
│   ├── portfolio_dashboard.png
│   └── solver_benchmark.png
├── gui.py               # Simple zero-dependency desktop UI (tkinter)
├── main.py              # CLI entry point
├── portfolio_optimization.ipynb  # Interactive walkthrough & benchmark notebook
├── pyproject.toml
└── requirements.txt
```

## How to Operate (Step-by-Step Guide)

### 0. One-Time Setup
```bash
git clone https://github.com/zen-code11/Portfolio-Optimization-Project.git
cd Portfolio-Optimization-Project
pip install -r requirements.txt
```

### Option 1: Desktop App (Easiest — No CLI Flags Needed)
```bash
python gui.py
```
1. Fill in your **Budget**, **Target Return (%)**, **Max Weight / Asset (%)**, **Top K** assets to select from the 45-asset pool, and **Risk-Free Rate (%)**.
2. Choose a **Lookback Period** (`6mo`, `12mo`, `2y`, `5y`).
3. Leave **"Use synthetic data (offline demo)"** checked to test instantly without internet, or **uncheck it** to download live NSE market prices (automatically cached in `data/prices_cache.csv`).
4. Click **Minimize Risk & Optimize** to view the **plain-English risk explanation**, solver summary, and whole-share allocation table right inside the **Results & Risk Explanation** tab.
5. Switch to the **Dashboard Graphs** tab to view the embedded 4-panel matplotlib charts inside the app (or click **Open PNG Dashboard**).

### Option 2: Command Line (`main.py`)
```bash
# Offline demo with default settings
python main.py --synthetic

# Live NSE market data with custom inputs
python main.py --budget 100000 --target-return 0.18 --max-weight 0.25 --top-k 12 --period 12mo

# Force fresh download (ignore cached CSV)
python main.py --refresh

# Print terminal table only (skip saving PNG charts)
python main.py --synthetic --no-plots
```

| Flag | Default | What It Controls |
| :--- | :---: | :--- |
| `--budget` | `100000` | Total investment amount in Rs |
| `--target-return` | `0.18` | Minimum expected annual return (`0.18` = 18%) |
| `--max-weight` | `0.25` | Cap on any single asset (`0.25` = 25%) |
| `--top-k` | `12` | Number of assets chosen from the 45-asset pool |
| `--risk-free` | `0.065` | Risk-free rate used for Sharpe ratio (`0.065` = 6.5%) |
| `--period` | `12mo` | Historical lookback window (`6mo`, `12mo`, `2y`, `5y`) |
| `--pca-components` | auto | Fixed PCA factor count (auto picks ≥85% variance) |
| `--refresh` | off | Re-download fresh NSE prices instead of using cache |
| `--synthetic` | off | Run offline with correlated synthetic market data |

### Option 3: Interactive Notebook (`portfolio_optimization.ipynb`)
Open `portfolio_optimization.ipynb` in Jupyter or VS Code, edit the parameter block in cell 1 (flip `USE_SYNTHETIC = False` for live NSE data), and click **Run All** to inspect inline charts, PCA scree plot, and the solver scaling benchmark.

### Run Automated Tests
```bash
pytest -v
```

### Quick Troubleshooting
- **"Target return / max weight constraints are infeasible":** Lower `--target-return`, increase `--max-weight`, or increase `--top-k` so the optimizer has enough high-return assets to clear the target.
- **Slow or empty `yfinance` download:** Check your internet connection, retry with `--refresh`, or use `--synthetic` / the GUI offline checkbox.
- **Changing the asset pool:** Edit `CANDIDATE_POOL` in `src/data.py` to add or remove NSE tickers.
