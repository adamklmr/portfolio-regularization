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
- **Notation (#17):** markdown and slides use the course notation Q = Σ̂ + ρI, f = ½xᵀQx + cᵀx, L = λ_max, μ = λ_min, κ = L/μ. Python code keeps the name `A` for the same matrix.
- **Multiplier sign convention (#16):** we use 𝓛 = f − λ(1ᵀw − b), like ν in lecture 4, so λ* > 0 is the optimal regularized variance. Lectures 5–6 use 𝓛 = f + v·h, so v = −λ* and their df*/db = −v equals our λ*.
- **Course material:** the lecture notebooks are in `../class/01.ipynb`–`07.ipynb` (outside the repo). The functions used for cross-checks are copied verbatim into `src/course_reference.py`.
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
- **Backtest conventions (decided, implemented in `src/backtest.py`):**
  - weights at rebalance row t use rows [t−T, t) only; held until the next rebalance (every 21 rows),
  - buy-and-hold drift between rebalances; turnover = Σ|w_target − w_drifted| (initial allocation not counted),
  - main results without costs; variant with 10 bps per unit turnover, subtracted on the rebalance day,
  - metrics: annualized vol (primary), geometric annualized return, Sharpe (rf = 0, arithmetic), max drawdown, turnover, mean max|w|, mean sum of shorts,
  - α selection: the rolling window is the "training set"; **validation 2015-07-01 → 2020-12-31** (choose α and T by lowest vol), **test 2021-01-01 → 2026-11-30** (evaluated once). The user asked about 70/15/15; it was rejected because only α is tuned and 15% blocks hold only ~21 rebalances.
- **Sensitivity method (decided):** an iid bootstrap of days is not used. With T = 60 it leaves ~38 distinct days, so Σ̂_b is singular (rank ≤ 37 < 45) and α = 0 is impossible. Instead: a parametric bootstrap (B = 200 draws of T returns from N(0, Σ̂)) and window shifts of 1–20 days.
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
- **Milestone 1 additions (#16, #17, #19, #27):**
  - two stopping rules reported: the residual rule (inside the solvers, ε = 1e-8) and the course rule ‖w_k − w*‖ < 1e-6·‖w*‖ (`steps_to_relative`). Course-rule counts: PGD 32769 / 10957 / 1578 / 172 / 15 and CG 66 / 64 / 37 / 17 / 7 at α = 0 / 0.0063 / 0.063 / 0.63 / 10. Same scaling as the residual rule; the figures use the residual rule.
  - lecture cross-check: `budget_portfolio` gives the same w (~1e-15) and v = −λ* (~1e-16), and the lecture `cg` takes exactly as many steps as our `conjugate_gradient`.
  - gradient check: lecture 1 central differences match Qw to ~1e-11 (relative).
  - section 6 also compares the finite-difference dV/db with the lecture formula −v.
- **Tests:** `tests/test_solvers.py` (29 tests: gradient check, solver agreement, lecture cross-check, shadow price, stopping rule) on a synthetic factor-model covariance and on the real window. Run with `python -m pytest -q` from the repo root (`pytest.ini` sets `pythonpath = .`).
- **Lecture 5 control experiment (#18, section 8):** `src/synthetic.py` reproduces the lecture data exactly (seed 0, n = 100, T = 60, rank 59). Lecture steepest descent takes 28387 / 2844 / 289 / 33 steps and lecture CG 37 / 36 / 31 / 14 at ρ = 1e-4 / 1e-3 / 1e-2 / 1e-1 (κ = 4.3e3 / 4.4e2 / 44 / 5.3), so steepest descent needs about 6κ steps. Our GMV PGD takes only 429 / 393 / 217 / 44 steps. The reason: Σ̂ has a 41-dimensional null space with eigenvalue exactly ρ, and from w0 = 1/n the error has no component in its part inside 1⊥. CG ≤ ~40 because Q has at most T distinct eigenvalues.

- **Milestone 3 (#20, #21, #22), section 9 of notebook 02:**
  - `src/solvers.py`: `projected_gradient(step="exact" | float | None, precondition=False)`, `heavy_ball` (tuned η, β from `heavy_ball_params`, μ and L on the constraint subspace), `precondition_diagonal`. `restricted_eigenvalues`, `budget_subspace_basis` and `project_budget` take an optional normal vector `a` (pᵀy = 1 after scaling). All share one core loop `_descent`; the default PGD path is bit-identical to before.
  - Key identity: e = w − w* follows the unconstrained lecture iteration on ΠQΠ (Π = I − 11ᵀ/n). Tests compare our exact-line-search and heavy-ball paths step by step with `course.gradient_descent` and `course.heavy_ball` (lecture 3 `heavy_ball` and `tuned` were copied into `course_reference.py`).
  - **Exact line search:** about 2× fewer steps than 1/L for α ≤ 1 (30526 → 14782 at α = 0, residual rule), still ∝ κ. The best fixed step 2/(μ+L) matches it by the course rule (15553 vs 15418) but needs the spectrum.
  - **Heavy ball (tuned):** 642 / 319 / 111 / 34 / 12 steps (residual rule) at α = 0 / 0.01 / 0.1 / 1 / 10, about 1.4× above the √κ reference, and about 9× more than CG. The residual first rises about 10× (not a descent method). η* = 3.27/L > 2/L, so β = 0 diverges at η*; everything from 1.5η* diverges; β = 0.9 gives about 340 steps for every stable η, and β = 0.99 about 3400.
  - **Diagonal preconditioning** (correlation matrix at ρ = 0): κ on the subspace 2615 → 1290 at α = 0 (full space 2775 → 1948). Iterations (course rule) fall only 1.4× (PGD 32769 → 22964, heavy ball 453 → 314) and not at all for α ≥ 0.1. The full-sample correlation matrix has κ ≈ 143, so the ill-conditioning is estimation noise, not scale (vols 16–56%); only ridge fixes it.
  - Figures: `02_iterations_vs_kappa.png` (now also exact line search and heavy ball), `02_momentum_curves.png`, `02_preconditioning.png`. Tests: 81 in total (36 new).

### Notebook `notebooks/03_sensitivity.ipynb` is done (#7, #18 oracle part)

- Same window as 02 (T = 60 ending 2026-10-30). Computation in `src/sensitivity.py` (`parametric_bootstrap`, `window_shift`, `iid_bootstrap_rank`, `weight_stats`, `synthetic_oracle`).
- iid bootstrap check: mean 38 distinct days and rank 37; 100% of the samples have a singular Σ̂.
- **Weight change ‖w_b − ŵ‖₂ (parametric bootstrap mean):** 1.05 at α = 0, 0.36 at α = 0.01, 0.17 at α = 0.1, 0.065 at α = 1, 0.017 at α = 10. A 1-day window shift gives 0.87 at α = 0 and 0.01 at α = 1. In the bootstrap, max|w| is 0.55 and the sum of shorts −2.4 at α = 0. ‖Δw‖ against κ(Q) has a log–log slope of about 1/2.
- **Synthetic oracle (true Σ known, 100 samples, T = 60):**
  - lecture 5 model: w_true ≈ 1/n (‖w_true − 1/n‖ = 0.003, 1/n variance 1.002 × the optimum), so the true variance falls monotonically in α (2.5× the optimum at α = 1e-3, about 1× at α = 100);
  - heterogeneous variant (`heterogeneous_model`: factor scale 0.1, idiosyncratic vols 15–45%): interior optimum α ≈ 5.6 at 1.38× the optimum, against 1/n at 1.46× and α = 1e-3 at 3.0×;
  - the in-sample variance at small α is up to ~1e-5 × the optimum (null-space directions look riskless).
- Figures: `03_weight_sensitivity.png`, `03_synthetic_oracle.png`.

### Notebook `notebooks/04_backtest.ipynb` is done (#8, #9)

- 48 backtests: α ∈ {0} ∪ logspace(−3, 1, 13), 1/n and Ledoit–Wolf, each for T = 60 / 90 / 120.
- **In-sample trap (T = 60, full OOS period):** α = 0 promises 4.5% vol in-sample and delivers 23.3% out of sample (1/n: 16.2%).
- **Full-period curve (descriptive):** OOS vol is lowest for α ≈ 0.2–1 for every T (about 13.2–13.5%); Ledoit–Wolf is about 13.5–14.0%.
- **Validation (2015-07 → 2020-12):** chose α* = 0.215, T* = 60 (val vol 14.7%; 1/n 18.6%, LW 15.0%, α = 0 24.1%).
- **Test (2021-01 → 2026-11), T = 60:**

  | strategy | vol | return | Sharpe | max DD | turnover | max\|w\| | shorts | Sharpe after 10 bps |
  |---|---|---|---|---|---|---|---|---|
  | ridge α* = 0.22 | 12.1% | 6.7% | 0.60 | −18.7% | 1.34 | 0.13 | −0.42 | 0.46 |
  | sample GMV (α = 0) | 22.5% | 2.8% | 0.24 | −35.6% | 7.35 | 0.53 | −2.59 | −0.15 |
  | Ledoit–Wolf | 12.0% | 6.4% | 0.58 | −21.5% | 1.22 | 0.12 | −0.37 | 0.46 |
  | 1/n | 13.7% | 15.6% | 1.13 | −17.7% | 0.05 | 0.02 | 0 | 1.13 |

- Message: ridge/LW give the lowest realized risk; 1/n has the best return/Sharpe in 2021–2026 (GMV underweights volatile winners; survivorship bias flatters 1/n). The project's claim is about risk.
- Figures: `04_oos_vol_vs_alpha.png`, `04_in_sample_trap.png`, `04_test_period.png`, `04_weights_over_time.png`.
- **Tests:** `tests/test_backtest.py` (16 tests: no look-ahead, drift and turnover by hand, holdings value, costs, metrics, the lecture 5 generator, sensitivity helpers). 45 tests in total.

### Milestone 4 (#10, #11, #12, #23, #24, #25) is done (merged to main: 9078793, dc8aba4, e7185e5)

- **`src/constrained.py`** (lecture 6–7 convention L = f + v(1ᵀw − 1) − Σuᵢwᵢ, so v = −λ*; works internally with A/s, s = tr(A)/n):
  - `kkt_check` (#25): lecture 6 procedure; reproduces the lecture 6 exercise (only candidate (e) optimal, v = 4/3, u₁ = 1/3).
  - `penalty_method` (#23): Q_c = A/s + 2c·11ᵀ; lecture `gradient_descent` (cold 1/n vs warm) and lecture `cg`.
  - `log_barrier_long_only` (#24): Newton on the budget hyperplane (KKT system with H = A + diag(1/(t w²))), step cut to 0.99 of the boundary + Armijo, t ← 10t until n/t < 1e-9; `support` = w > 1/√t.
  - `polish_support`: exact GMV on the support (closed form on a sub-matrix) → exact long-only solution; `long_only_cvxpy` for verification (cvxpy 1.9.4 now installed locally).
- `src/backtest.py`: `long_only_gmv(alpha)`; `src/sensitivity.py`: optional `solver=` hook (default unchanged); `src/spectrum.py`: `mp_edges`, `mp_density`, `correlation_eigenvalues`, `pooled_correlation_eigenvalues`.
- **Notebook 05 (`05_constraints.ipynb`), same T = 60 window ending 2026-10-30:**
  - **Penalty (α = 1):** ‖w_c − w*‖ 3.4e-3 → 3.4e-7 for c = 1 → 1e4 (∝ 1/c), v_c → −λ* (relative error = |h|), h < 0 (under-invested). κ(Q_c) 184 → 1.8e6 (∝ c). Steepest descent 708 / 6920 / 69047 steps, none within 100000 for c ≥ 1000; warm start 708 / 6096 / 42958 (on synthetic data warm can be slower: cold start 1/n is feasible). CG 15–19 steps (rank-one penalty = one outlier eigenvalue).
  - **Barrier (α = 0):** 90 Newton steps over 12 values of t (2–12 each), a few ms; 21 of 45 held, 24 at zero; ‖w_t − w*‖ = 5.9e-8 at t = 1e11; smallest active u ≈ 5.7e-4·s (non-degenerate).
  - **KKT:** raw barrier, polished and cvxpy all pass (polished stationarity 1e-15, = cvxpy to 1e-16, raw within 3e-8); unconstrained GMV infeasible; 1/n fails stationarity. In-sample vol 4.0% → 5.0% long-only.
  - **Active set:** 15 of 24 excluded were shorts in the unconstrained GMV; the rest hedging partners (CVX dropped with COP/SLB shorts, XOM kept; NEE/SO pair → DUK). Excluded are not more volatile (26% vs 28% held). Financials and Consumer staples fully excluded on this window. u-cost of 1%: SLB/ADBE/GS ≈ 1.9% variance, UPS/COST ≈ 0.04–0.1%.
  - **Sensitivity (bootstrap B = 200):** long-only α = 0 mean ‖Δw‖ 0.17 vs ridge 1.05 (6×), ≈ ridge α = 0.1; with ridge 0.17 / 0.13 / 0.063 / 0.017 at α = 0.01 / 0.1 / 1 / 10.
  - **OOS:** long-only validation curve flat in α; chosen long-only α = 0, T = 120 (val 14.81%) vs ridge α* = 0.22, T = 60 (14.67%). Test: long-only 11.6% vol, 9.7% return, Sharpe 0.85, turnover 0.56, Sharpe after 10 bps 0.80 (T = 60: 12.0%); ridge 12.1% / 6.7% / 0.60 / 1.34 / 0.46; LW 12.0%; 1/n 13.7%; sample GMV 22.5%.
  - Figures: `05_penalty.png`, `05_barrier_path.png`, `05_long_only_weights.png`, `05_long_only_oos.png`.
- **Notebook 01, Marchenko–Pastur (#12):** correlation eigenvalues pooled over non-overlapping windows (49 for T = 60, 24 for T = 120). q = 0.75: λ± = 0.018 / 3.48, noise-only κ ≈ 194; 2.4 eigenvalues per window above λ+ (largest ≈ 14); 6% below λ− (22% at T = 120); median observed κ ≈ 1740 at T = 60 (356 at T = 120); full sample κ(corr) = 143, λ_min = 0.11. Laloux σ² = 1 − λ_max/n ≈ 0.68 fits the T = 60 bulk well. Message: bulk = noise, bottom tail = structure (correlated pairs) spread further by noise; ridge lifts exactly that tail. Figure `01_marchenko_pastur.png`.
- **Notebook 04, BTC (#10, section 7):** `load_returns(include_btc=True)` (cached as `data/returns_..._btc.parquet`, 2994 × 46), median scale, T = 60. BTC vol 65%, mean correlation 0.11. α* = 0.22 again. Test: ridge 12.22% → 12.25% vol (return 6.6% → 7.4%, Sharpe 0.59 → 0.64), LW 12.04% → 12.03%, sample GMV 22.5% → 23.2%. BTC weight mean ≈ 2% (test period 0.7%), ridge short 21% of rebalances, sample GMV −10%…+18% (short 36%). Figure `04_btc.png`.
- **Tests:** `tests/test_constrained.py` and `tests/test_spectrum.py` (new) + long-only and solver-hook tests in `tests/test_backtest.py`; 105 in total.

### Milestone 5 (#13, #14, #15, #26): deliverables (branch `feature/GH-15-final-deliverables`, not yet committed)

- **The user builds the slide deck (pptx) alone.** Claude supplies the material only.
- **`notebooks/00_main.ipynb`:** the hand-in notebook (the assignment asks for "one notebook or script"; 01–05 are the appendices). Sections: problem and data (κ by T, Marchenko–Pastur), model (KKT, multiplier checks), methods (sweep of PGD / heavy ball / CG against κ), sensitivity (bootstrap B = 100), out-of-sample at T = 60 (α* = 0.215, in-sample trap figure, test table with long-only), long-only barrier and KKT, course links table (#26), conclusions and limitations, AI usage statement. It runs in about 4 s and its numbers match 01–05 (long-only at T = 60 has test vol 12.0%, return 8.6%, Sharpe 0.75).
- **Course-link notes (#26)** in 02 (Section 2: lecture 7 §3 penalty, lecture 4 §3 ridge regression, lecture 2 §3 one-step Newton; Section 4: lecture 3 §4 zig-zag) and in 04 (Section 4: lecture 4 validation exercise).
- **Notebook 01** gained a `save()` helper and now also saves `01_spectrum.png`, `01_kappa_vs_alpha.png` and `01_gmv_weights.png`.
- **`docs/presentation_notes.md`:** 8 slides with figure, key numbers and a speaker script (about 5 min), likely questions, and the AI usage text (with a placeholder for the teammate).
- **README rewritten (#15):** overview, notebook guide, how to run, results, limitations, course links, AI usage.
- **Clean-copy re-run (2026-12-12):** clone plus working-tree changes, with figures deleted first. 105 tests pass; 00–05 run without errors (00: 4 s, 02: 35 s, 05: 36 s, the others ≤ 5 s); all 20 figures are byte-identical. Executed with plain Python (exec of the cells), because nbconvert is not installed.

## Repository and workflow (decided or pending)

- **Suggested repo name:** `portfolio-regularization`, private.
- **Planned layout:**
  ```
  portfolio-regularization/
  ├── data/            # cached prices / returns Parquet (small, commit it)
  ├── src/
  │   ├── data.py      # download, cleaning, load_returns()
  │   ├── solvers.py   # closed form, KKT system, projected gradient (+ exact line search, preconditioning), heavy ball, CG
  │   ├── course_reference.py  # lecture functions, verbatim, for cross-checks
  │   ├── synthetic.py     # lecture 5 factor model (exact) + heterogeneous variant
  │   ├── sensitivity.py   # bootstrap, window shift, synthetic oracle (optional solver hook)
  │   ├── constrained.py   # penalty, log barrier (Newton), KKT check, support polish, cvxpy reference
  │   ├── spectrum.py      # Marchenko–Pastur density/edges, pooled correlation eigenvalues
  │   └── backtest.py  # rolling out-of-sample evaluation (ridge, long-only, LW, 1/n)
  ├── notebooks/       # 00_main (hand-in), 01_data_and_exploration, 02_solvers, 03_sensitivity, 04_backtest, 05_constraints
  ├── figures/         # figures for the slides
  ├── docs/            # presentation_notes.md (slide outline, speaker notes, AI usage text)
  ├── tests/           # pytest checks (solvers, backtest, synthetic, sensitivity, constrained, spectrum)
  ├── requirements.txt
  └── README.md
  ```
- **Notebook conventions:** use `nbstripout` to avoid merge conflicts, and keep computation in `.py` modules with notebooks only calling them and plotting.
- **Workflow:** GitHub repo (option B) with the layout above in place: `src/`, `notebooks/`, `data/` (Parquet in repo), `figures/`, `requirements.txt`, `.gitignore`. Notebooks find the repo root (folder containing `src/`) and add it to `sys.path`; in Colab, clone the repo first.

## Next steps

1. ~~Create the repo and move the helper functions into `src/`, adding `load_returns()`.~~ Done.
2. ~~**`02_solvers.ipynb`:** closed form, KKT, projected gradient, CG; agreement; iterations vs κ; multiplier.~~ Done.
3. ~~**`03_sensitivity.ipynb`:** sensitivity of the weights (parametric bootstrap, window shift) and the synthetic oracle.~~ Done.
4. ~~**`04_backtest.ipynb`:** the rolling out-of-sample backtest.~~ Done, including the BTC variant (#10, section 7).
5. ~~**Milestone 3 (#20–#22):** exact line search, heavy ball, diagonal preconditioning in notebook 02.~~ Done (merged, PR #31).
6. ~~**Milestone 4 (#10, #11, #12, #23, #24, #25):** notebook 05, Marchenko–Pastur in 01, BTC in 04.~~ Done (merged).
7. **Milestone 5:** ~~00_main, course links (#26), README (#15), presentation notes, clean re-run~~ done (not yet committed). Remaining: the user builds the deck (#13) from `docs/presentation_notes.md`, the teammate fills in their AI usage (#14), and the team rehearses the talk (#15).

**Effort estimate:** about 22–33 person-hours in total. Compute needs are negligible: 50×50 matrices, and a laptop or Colab is enough with no GPU.
