# Project context: Estimation Error and Regularization in Portfolio Optimization

University course project for **Advanced Optimization**. The course offers 15 topics (in `projects.pdf`), and this team chose **Project 3**. There are two team members, who usually talk in Hungarian. Reply in the language the user writes in.

## Assignment (from projects.pdf)

**Main idea:** a covariance matrix estimated from a short history is noisy and ill-conditioned, and the optimal portfolio is very sensitive to it. The project studies how regularization stabilizes the solution.

**Optimization topics:**
- ridge regularization and conditioning of the problem,
- sensitivity of solutions, and the meaning of the multipliers under the budget constraint,
- gradient-based and direct solvers.

**Suggested tasks:**
1. Compute the condition number of Σ̂ + ρI, and the convergence of gradient descent for different ρ.
2. Perturb the data and measure how much the optimal weights change.
3. Compare the out-of-sample performance of regularized and unregularized portfolios.

**Data requirement:** many assets relative to the estimation window, for example 30–50 assets and 60–120 observations. Otherwise Σ̂ is not ill-conditioned.

**Deliverables (all projects):**
- one Python notebook or script,
- a slide deck of about 5 minutes covering problem, model, method, experiments and conclusions,
- a final slide with an AI usage statement saying which tools were used and for what.

**Encouraged content:** the math formulation, an explanation of the algorithms, experiments on real data, visualizations, and a discussion of limitations and extensions.

## Model (decided)

The model is the global minimum-variance (GMV) portfolio with only the budget constraint. Shorting is allowed and no expected returns (μ) are used, because μ estimation noise would swamp the effect being studied.

```
min_w  ½ wᵀ(Σ̂ + ρI) w     s.t.  1ᵀw = 1          (A = Σ̂ + ρI)

w*  = A⁻¹1 / (1ᵀA⁻¹1)
λ*  = 1 / (1ᵀA⁻¹1)  =  w*ᵀ A w*        (multiplier = optimal regularized variance)
κ(A) = (λ_max + ρ) / (λ_min + ρ)
```

Key facts to present:
- **Limits of ρ:** ρ → 0 gives the classic, unstable GMV, and ρ → ∞ gives equal weights (1/n).
- **Ridge as a penalty:** the ridge term equals the penalty (ρ/2)‖w‖², so it punishes large long and short positions.
- **Effect on the spectrum:** adding ρI shifts every eigenvalue by ρ and leaves the eigenvectors unchanged.
- **Convexity:** the problem is convex when A is positive definite, so the KKT conditions are both necessary and sufficient.
- **KKT system:** `[[A, 1], [1ᵀ, 0]] @ [w, −λ] = [0, 1]`.
- **Projected gradient descent:**
  - step size 1/L, with L = λ_max + ρ,
  - projection onto the budget hyperplane: `w ← w − ((1ᵀw − 1)/n)·1`,
  - about κ·ln(1/ε) iterations, where the relevant κ is that of A restricted to the subspace 1⊥, which is at most κ(A).
- **Long-only (wᵢ ≥ 0)** is an optional extension. It needs full KKT with inequalities, and it acts as a regularizer in its own right.

## Decisions and conventions

- **Scale of ρ:** ρ is relative, `ρ = α · s(Σ̂)`, where s is the mean diagonal variance (tr(Σ̂)/n). Use the **median** when BTC is included, because BTC inflates the mean. α runs on a log grid, roughly 1e-5 to 10. Daily return variances are about 1e-4, so absolute ρ values are meaningless.
- **Direct solvers:** use Cholesky (`scipy.linalg.cho_factor` / `cho_solve`) or `np.linalg.solve`. Never use `np.linalg.inv` to solve.
- **Data:**
  - daily adjusted closes from yfinance, `auto_adjust=True`,
  - fixed dates `START="2015-01-01"`, `END="2026-12-01"` (yfinance `end` is exclusive, so the last day is 2026-11-30),
  - download once, cache to Parquet (`pyarrow`; originally CSV), and never re-download on every run (Yahoo rate-limits heavily),
  - simple (not log) returns.
- **Bitcoin (BTC-USD):** an optional side experiment behind the `INCLUDE_BTC` flag, not part of the main dataset.
  - Align BTC prices to stock trading days **before** computing returns, so Monday's return includes the weekend.
  - Known limitation: Yahoo's BTC close is at UTC midnight, while stocks close at 4pm New York time.
- **Backtest plan:**
  - rolling estimation window T = 60, 90 or 120 days, monthly rebalance (21 trading days),
  - compare ρ = 0, several ρ values, equal weights (1/n) and Ledoit–Wolf (`sklearn.covariance.LedoitWolf`),
  - metrics: realized out-of-sample volatility (primary), turnover, Sharpe, max drawdown,
  - avoid look-ahead bias: either show the full ρ curve, or tune α on early data and test on later data.
- **Limitations to mention:**
  - survivorship bias, since tickers were chosen as today's large caps,
  - spin-offs Yahoo may not adjust for: PFE/Viatris (Nov 2020) and MRK/Organon (Jun 2021), each a small one-day effect of about 3–6%.
- **Tools:**
  - use: numpy, pandas, scipy, matplotlib, sklearn (Ledoit–Wolf), and cvxpy only for verification or the long-only extension,
  - avoid as the main solver: PyPortfolioOpt and Riskfolio-Lib, which hide the optimization the course wants to see,
  - avoid: heavy backtest frameworks (zipline, backtrader) and generic SLSQP as the main method.
- **Notebook language:** English everywhere: file names, markdown, plot labels, printed output and code (the team still chats in Hungarian).

## Asset universe (45 stocks, 10 sectors)

Defined in `src/data.py` (sector keys in English; they appear in plot legends):

```python
STOCKS = {
    "Technology":              ["AAPL", "MSFT", "NVDA", "ORCL", "CSCO", "ADBE"],
    "Communication":           ["GOOGL", "META", "VZ", "TMUS", "DIS"],
    "Financials":              ["JPM", "BAC", "WFC", "GS", "AXP"],
    "Health care":             ["JNJ", "PFE", "MRK", "UNH", "ABT", "LLY"],
    "Consumer staples":        ["PG", "KO", "PEP", "WMT", "COST"],
    "Consumer discretionary":  ["AMZN", "HD", "MCD", "NKE"],
    "Energy":                  ["XOM", "CVX", "COP", "SLB"],
    "Industrials":             ["CAT", "UNP", "LMT", "DE", "UPS"],
    "Utilities":               ["NEE", "DUK", "SO"],
    "Materials / real estate": ["SHW", "AMT"],
}
```

## Progress so far

### Notebook `notebooks/01_data_and_exploration.ipynb` is done (first run in Colab, re-verified locally)

What it does:
1. Loads cached prices from the repo's `data/` (downloads with retries only if missing; originally cached on Google Drive).
   - Price file: `prices_2015-01-01_2026-12-01_73df33.parquet`.
   - Returns file: `returns_2015-01-01_2026-12-01_73df33_stocks.parquet` (or `..._btc.parquet`).
   - The 6-character tag is an md5 hash of the sorted ticker list.
2. Cleaning:
   - trading days are days where at least half of the stocks have a price,
   - stocks with more than 1% missing data are dropped (none were),
   - gaps of up to 3 days are forward-filled, and remaining incomplete rows are dropped.
3. Flags any |daily return| > 25% for manual review.
4. Figures:
   - annualized volatility per asset, colored by sector,
   - eigenvalue spectrum of Σ̂ for T = 30, 60, 120 and the full sample,
   - κ(Σ̂ + ρI) against α,
   - GMV weights for α = 0, 0.1 and 10 on the last 60 days.

Helper functions now live in `src/solvers.py` (`cond_number` treats eigenvalues below `1e-12·λ_max` as zero); data loading in `src/data.py` (`load_prices`, `clean_prices`, `compute_returns`, `load_returns`, `find_big_moves`, plus `STOCKS`, `TICKERS`, `SECTOR_OF`, `START`, `END`). Original versions:

```python
def sample_cov(R):                          # (T x n) returns -> (n x n) covariance
    return np.cov(np.asarray(R), rowvar=False)

def rho_from_alpha(Sigma, alpha, scale="mean"):
    d = np.diag(Sigma)
    s = d.mean() if scale == "mean" else np.median(d)
    return alpha * s

def gmv_weights(Sigma, rho=0.0):            # closed form via Cholesky; returns (w, lambda*)
    n = Sigma.shape[0]
    A = Sigma + rho * np.eye(n)
    x = cho_solve(cho_factor(A), np.ones(n))
    lam = 1.0 / x.sum()
    return lam * x, lam

def cond_number(Sigma, rho=0.0):
    ev = np.linalg.eigvalsh(Sigma)
    lo = max(ev[0], 0.0) + rho
    return np.inf if lo <= 0 else (ev[-1] + rho) / lo
```

### Results on the real data

- **Return matrix:** 2994 trading days × 45 stocks, from 2015-01-05 to 2026-11-30.
- **Volatility range:** about 18% (KO, JNJ, PG) up to about 49% (NVDA), annualized.
- **Extreme days, all genuine market events:**
  - SLB −27% (2020-03-09) and COP +25% (2020-03-24): Covid crash and oil price war,
  - META −26% (2022-02-03),
  - NVDA +30% (2016-11-11): earnings,
  - ORCL +36% (2025-09-10),
  - NVDA +31.5% (2026-11-23): Jensen Huang reinstated as CEO, after a −14% day on 2026-11-20.
- **Caveat:** the most recent 60–120 day window contains this unusual November 2026 NVDA episode. Consider a calmer window for the presentation figures.
- **Condition numbers at ρ = 0:**
  - T = 30: ∞ (16 zero eigenvalues, matching n − T + 1 = 16),
  - T = 60: about 4.0e3,
  - T = 90: about 9.4e2,
  - T = 120: about 4.9e2,
  - full sample: about 2.0e2.
- **κ for T = 60 as α grows:** about 1000 at α = 0.01, about 130 at α = 0.1, about 14 at α = 1.
- **GMV weights on the last 60 days:**

  | α | Sum of shorts | Max \|w\| | In-sample annualized vol |
  |---|---|---|---|
  | 0 | −3.21 | 0.74 (CVX) | 4.6% |
  | 0.1 | −0.61 | 0.13 | 6.7% |
  | 10 | 0 (≈ 1/n) | 0.03 | 12.3% |

  In-sample, α = 0 looks best. That is the trap the out-of-sample backtest should expose.
- **Checks:** sum(w) = 1, and λ* equals wᵀAw in all three cases.

### Notebook `notebooks/02_solvers.ipynb` is done (run locally)

- Window: T = 60 ending **2026-10-30** (2026-08-07 → 2026-10-30), chosen to exclude the Nov 2026 NVDA episode; κ(Σ̂) ≈ 2.8e3, s(Σ̂) ≈ 3.2e-4.
- `src/solvers.py` now has `gmv_kkt` (KKT system via LU, supports `budget`), `projected_gradient` and `conjugate_gradient` (both return `IterResult` with residual history), `regularize`, `restricted_eigenvalues` (A on 1⊥), `budget_subspace_basis`. `src/data.py` has `estimation_window(returns, T, end)`.
- PGD stopping rule: projected gradient ‖Aw − mean(Aw)·1‖ relative to start; CG runs on Ax = 1 then normalizes.
- **Agreement:** all four solvers match the closed form (KKT ~1e-15, CG ~1e-11, PGD ≤ 1e-8 at tol 1e-10); budget holds to 1e-16.
- **Iterations to ε = 1e-8:**

  | α | κ(A) | PGD | CG |
  |---|---|---|---|
  | 0 | 2775 | 30526 | 72 |
  | 0.01 | 724 | 8166 | 67 |
  | 0.1 | 96 | 1192 | 37 |
  | 1 | 10.8 | 149 | 17 |
  | 10 | 2.0 | 23 | 8 |

  PGD scales linearly with κ and stays below the bound ln(1/ε)/(−ln(1−1/κ)). CG levels off at about 70 iterations (> n = 45 because rounding breaks conjugacy). L/μ on 1⊥ is almost equal to κ(A) here.
- **Multiplier:** a finite difference dV/db at b = 1 reproduces λ* to about 1e-12 (shadow price). In λ* = wᵀΣ̂w + ρ‖w‖², the in-sample vol rises from 4.0% to 8.4% (the 1/n value), and the penalty overtakes the variance near α ≈ 1.5.
- **Runtime (45×45):** Cholesky and KKT about 25–30 µs; CG about 0.1–0.4 ms; PGD about 0.27 s at α = 0 and 1.2 ms at α = 1.
- Figures saved to `figures/`: `02_convergence_curves.png`, `02_iterations_vs_kappa.png`, `02_multiplier_decomposition.png`.

## Repository and workflow (decided or pending)

- **Suggested repo name:** `portfolio-regularization`, private.
- **Planned layout:**
  ```
  portfolio-regularization/
  ├── data/            # cached prices / returns Parquet (small, commit it)
  ├── src/
  │   ├── data.py      # download, cleaning, load_returns()
  │   ├── solvers.py   # closed form, KKT system, projected gradient
  │   └── backtest.py  # rolling out-of-sample evaluation
  ├── notebooks/       # 01_data_and_exploration, 02_solvers, 03_sensitivity, 04_backtest
  ├── figures/         # figures for the slides
  ├── requirements.txt
  └── README.md
  ```
- **Notebook conventions:** use `nbstripout` to avoid merge conflicts, and keep computation in `.py` modules with notebooks only calling them and plotting.
- **Workflow:** GitHub repo (option B) with the layout above in place: `src/`, `notebooks/`, `data/` (Parquet in repo), `figures/`, `requirements.txt`, `.gitignore`. Notebooks find the repo root (folder containing `src/`) and add it to `sys.path`; in Colab, clone the repo first.

## Next steps

1. ~~Create the repo and move the helper functions into `src/`, adding `load_returns()`.~~ Done.
2. ~~**`02_solvers.ipynb`:** closed form, KKT, projected gradient, CG; agreement; iterations vs κ; multiplier.~~ Done.
3. **`03_sensitivity.ipynb`:** bootstrap-resample returns within a window and plot ‖Δw‖, max |w| and the sum of shorts against ρ.
4. **`04_backtest.ipynb`:** the rolling out-of-sample backtest described above, plus the optional BTC variant.
5. **Slides:** 6–8 slides plus the AI usage slide.

Possible extensions: long-only constraint, Marchenko–Pastur comparison of the eigenvalue spectrum, and the BTC side experiment.

**Effort estimate:** about 22–33 person-hours in total. Compute needs are negligible: 50×50 matrices, and a laptop or Colab is enough with no GPU.
