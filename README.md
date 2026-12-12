# portfolio-regularization

Course project for **Advanced Optimization** (Project 3: *Estimation Error and Regularization in Portfolio Optimization*).

A covariance matrix estimated from a short history is noisy and ill-conditioned, and the minimum-variance portfolio is very sensitive to it. We study the ridge-regularized global minimum-variance (GMV) portfolio

```
min ½ wᵀ(Σ̂ + ρI)w   s.t.   1ᵀw = 1
```

on 45 US large caps (daily returns 2015-01 → 2026-11), with T = 60–120 days of history per estimate. We look at three things: the conditioning and the convergence of direct and gradient-based solvers, the sensitivity of the weights, and the out-of-sample risk.

## Where to start

**`notebooks/00_main.ipynb`** is the hand-in notebook. It covers the whole project (problem, model, methods, experiments, extensions, course links, conclusions) and runs in a few seconds. Notebooks 01–05 are the detailed appendices:

| Notebook | Content | Runtime |
|---|---|---|
| `00_main` | the whole project in one notebook | seconds |
| `01_data_and_exploration` | data download and cleaning, eigenvalue spectrum, κ against ρ, Marchenko–Pastur | < 1 min |
| `02_solvers` | closed form, KKT system, projected gradient, CG; exact line search, heavy ball, preconditioning; multiplier; lecture cross-checks; lecture 5 control experiment | ~ 1 min |
| `03_sensitivity` | parametric bootstrap, window shift, synthetic oracle with known Σ | ~ 1 min |
| `04_backtest` | rolling out-of-sample backtest (ridge, Ledoit–Wolf, 1/n), validation/test split, Bitcoin side experiment | ~ 1 min |
| `05_constraints` | penalty and log-barrier methods, lecture 6 KKT check, long-only GMV | ~ 1 min |

Material for the slides (outline, figure files, numbers, speaker notes, AI usage text): `docs/presentation_notes.md`.

## Layout

```
data/        cached prices / returns as Parquet (no re-download needed)
src/
  data.py      download, cleaning, load_returns()
  solvers.py   closed form, KKT system, projected gradient (exact line search,
               diagonal preconditioning), heavy-ball momentum, conjugate gradient
  backtest.py  rolling out-of-sample evaluation (ridge, long-only, Ledoit–Wolf, 1/n)
  course_reference.py  lecture functions (verbatim) used for cross-checks
  synthetic.py   lecture 5 factor model and a heterogeneous variant
  sensitivity.py bootstrap / window-shift sensitivity, synthetic oracle
  constrained.py penalty and log-barrier methods, KKT check, long-only GMV
  spectrum.py    Marchenko–Pastur comparison of the eigenvalue spectrum
notebooks/   00_main (hand-in), 01_data_and_exploration, 02_solvers, 03_sensitivity,
             04_backtest, 05_constraints
figures/     figures for the slides
docs/        presentation notes
tests/       pytest checks (solvers, backtest, sensitivity, constrained methods, spectrum)
```

## How to run

```bash
pip install -r requirements.txt
nbstripout --install          # strip notebook outputs on commit (run once per clone)
python -m pytest -q           # 105 tests
jupyter lab notebooks/00_main.ipynb
```

The data is committed in `data/`, so nothing is downloaded. `yfinance` is only needed to rebuild the cache, and `cvxpy` is only used for verification (the tests that need it are skipped without it).

**Colab:** clone the repo, `%cd` into it, run `pip install -r requirements.txt`, then open a notebook. The first cell of every notebook finds the repo root and adds it to `sys.path`.

In your own code:

```python
from src.data import load_returns
from src.solvers import sample_cov, rho_from_alpha, gmv_weights

returns = load_returns()                      # 2994 days x 45 stocks, from data/
S = sample_cov(returns.iloc[-60:])
w, lam = gmv_weights(S, rho_from_alpha(S, 0.2))   # ridge GMV weights and multiplier
```

## Results

- **Conditioning.** With T = 60 days for n = 45 assets, κ(Σ̂) ≈ 2800–4000 (singular for T < n). Most of the spread is noise: Marchenko–Pastur predicts κ ≈ 194 for pure noise, and the observed median is ≈ 1740. Ridge (ρ = α · mean variance) brings κ down to ≈ 11 at α = 1.
- **Solvers.** All solvers agree with the closed form. Projected gradient descent needs ~κ iterations (30526 at α = 0, 149 at α = 1); heavy ball and CG need ~√κ (642 / 72 at α = 0). Exact line search only halves the gradient iterations, and diagonal scaling gains at most 1.4×, because the ill-conditioning is estimation noise, which only regularization removes.
- **Multiplier.** λ* is the optimal regularized variance and the shadow price of the budget (a finite difference reproduces it to ~1e-12).
- **Sensitivity.** Without ridge, the GMV weights change by about their own size under a resample (‖Δw‖ ≈ 1.05) or a one-day window shift (0.87). α = 0.1–1 cuts this by 6–16×.
- **Out of sample** (test 2021–2026, α chosen on 2015–2020): ridge GMV 12.1% volatility against 22.5% for the sample GMV (which promises 4.6% in-sample) and 13.7% for 1/n. Ledoit–Wolf gives 12.0%.
- **Long-only** (log barrier + Newton, checked with the lecture 6 KKT test and cvxpy): the constraint is itself a regularizer, with 6× more stable weights than the sample GMV and 11.6% test volatility.
- **Bitcoin** as a 46th asset leaves the regularized portfolio's risk unchanged (weight ≈ 2%).

## Limitations

- **Survivorship bias:** the stocks are today's large caps, chosen with hindsight, which flatters every long portfolio, especially 1/n.
- **Corporate actions:** Yahoo may not adjust the PFE/Viatris (Nov 2020) and MRK/Organon (Jun 2021) spin-offs; each is a one-day effect of about 3–6%.
- **Bitcoin timing:** Bitcoin's close is at UTC midnight, the stocks' at 4pm New York time.
- **Testing:** there is one test period of six years (about 70 rebalances).
- **Model:** variance only, with no expected returns, and transaction costs only as a 10 bps variant.

## Connection to the course

Ridge as a penalty (lecture 7) and as ridge regression with ρ chosen by validation (lecture 4); the direct solve as one Newton step on a quadratic (lecture 2); κ = L/μ, line search and heavy ball (lecture 3); the budget KKT system and CG (lecture 5); the KKT check (lecture 6); penalty and barrier methods (lecture 7). The full table is in `00_main`, Section 6. The lecture functions used for cross-checks are copied verbatim into `src/course_reference.py`.

## AI usage

Claude Code (Anthropic, Claude Opus 5.5) was used as a coding assistant for planning, implementation of `src/` and the tests, notebook drafting, lecture cross-checks and write-ups. The modelling decisions were made by the team, and every result is checked by the test suite and was re-run by us. The full statement is in `00_main`, Section 8.
