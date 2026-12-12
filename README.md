# portfolio-regularization
School based project for "Estimation Error and Regularization in Portfolio Optimization"

Ridge-regularized global minimum-variance portfolio on 45 US large caps (2015-01 – 2026-11):
conditioning, solver convergence, sensitivity and out-of-sample performance.

## Layout

```
data/        cached prices / returns as Parquet (no re-download needed)
src/
  data.py      download, cleaning, load_returns()
  solvers.py   closed form, KKT system, projected gradient (exact line search,
               diagonal preconditioning), heavy-ball momentum, conjugate gradient
  backtest.py  rolling out-of-sample evaluation
  course_reference.py  lecture functions (verbatim) used for cross-checks
  synthetic.py   lecture 5 factor model and a heterogeneous variant
  sensitivity.py bootstrap / window-shift sensitivity, synthetic oracle
  constrained.py penalty and log-barrier methods, KKT check, long-only GMV
  spectrum.py    Marchenko–Pastur comparison of the eigenvalue spectrum
notebooks/   01_data_and_exploration, 02_solvers, 03_sensitivity, 04_backtest, 05_constraints
figures/     figures for the slides
tests/       pytest checks (solvers, backtest, synthetic data, sensitivity)
```

## Setup

```bash
pip install -r requirements.txt
nbstripout --install          # strip notebook outputs on commit (run once per clone)
python -m pytest -q           # solver checks (tests/)
```

In a notebook (the first cell adds the repo root to `sys.path`):

```python
from src.data import load_returns
from src.solvers import sample_cov, rho_from_alpha, gmv_weights

returns = load_returns()      # 2994 days x 45 stocks, from data/
```

Colab: clone the repo, `%cd` into it, `pip install -r requirements.txt`, then open the notebook.

## Results (so far)

- Ridge lowers κ(Σ̂ + ρI) by orders of magnitude, and gradient descent needs ~κ iterations (CG ~√κ).
  Exact line search only halves the gradient iterations, heavy ball needs ~√κ, and diagonal scaling
  (correlation matrix) gains at most 2× in κ: the ill-conditioning is estimation noise, which only ridge removes.
- Without ridge the GMV weights change by about their own size under a resample or a 1-day window shift; ridge (α = 0.1–1) cuts this by 6–16×.
- Out of sample (test 2021–2026, α chosen on 2015–2020): ridge GMV 12.1% volatility vs. 22.5% for the sample GMV and 13.7% for 1/n; Ledoit–Wolf 12.0%.
- Most eigenvalues of a 60-day correlation matrix are indistinguishable from Marchenko–Pastur noise;
  the smallest ones (which drive the extreme GMV positions) are what ridge lifts.
- Long-only GMV (log barrier + Newton, checked with the lecture 6 KKT test and cvxpy) is itself a
  regularizer: 6× more stable weights than the sample GMV and test volatility 11.6% vs 12.1% for ridge.
- Adding Bitcoin as a 46th asset leaves the regularized portfolio's risk unchanged (weight ≈ 2%).
