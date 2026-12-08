# portfolio-regularization
School based project for "Estimation Error and Regularization in Portfolio Optimization"

Ridge-regularized global minimum-variance portfolio on 45 US large caps (2015-01 – 2026-11):
conditioning, solver convergence, sensitivity and out-of-sample performance.

## Layout

```
data/        cached prices / returns as Parquet (no re-download needed)
src/
  data.py      download, cleaning, load_returns()
  solvers.py   closed form, KKT system, projected gradient, conjugate gradient
  backtest.py  rolling out-of-sample evaluation
notebooks/   01_data_and_exploration, 02_solvers, 03_sensitivity, 04_backtest
figures/     figures for the slides
```

## Setup

```bash
pip install -r requirements.txt
nbstripout --install          # strip notebook outputs on commit (run once per clone)
```

In a notebook (the first cell adds the repo root to `sys.path`):

```python
from src.data import load_returns
from src.solvers import sample_cov, rho_from_alpha, gmv_weights

returns = load_returns()      # 2994 days x 45 stocks, from data/
```

Colab: clone the repo, `%cd` into it, `pip install -r requirements.txt`, then open the notebook.
