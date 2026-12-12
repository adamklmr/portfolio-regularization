"""Rolling out-of-sample backtest of minimum-variance portfolios.

Design (see notebooks/04_backtest.ipynb):
- At rebalance row t the weights are computed from the T rows [t−T, t) only (no look-ahead),
  and held from row t until the next rebalance (every `step` rows, default 21 ≈ monthly).
- Between rebalances the holdings drift with prices (buy and hold). Turnover at a rebalance is
  Σ|w_target − w_drifted|; the initial allocation is not counted.
- Optional proportional cost: cost_bps · 1e-4 · turnover is subtracted from the return of the
  first day of the holding period.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from .constrained import log_barrier_long_only
from .solvers import gmv_weights, rho_from_alpha, sample_cov

TRADING_DAYS = 252


# ---------------------------------------------------------------- weight rules
# Each rule maps a (T x n) array of past returns to a weight vector that sums to 1.

def ridge_gmv(alpha, scale="mean"):
    """GMV with ridge: Q = Σ̂ + ρI, ρ = α · s(Σ̂). α = 0 is the plain sample GMV."""
    def rule(window):
        S = sample_cov(window)
        return gmv_weights(S, rho_from_alpha(S, alpha, scale))[0]
    rule.__name__ = f"ridge_gmv(alpha={alpha:g})"
    return rule


def long_only_gmv(alpha=0.0, scale="mean"):
    """Long-only GMV (w ≥ 0) with optional ridge, solved by the log-barrier method (notebook 05)."""
    def rule(window):
        S = sample_cov(window)
        return log_barrier_long_only(S, rho_from_alpha(S, alpha, scale), record_path=False).w
    rule.__name__ = f"long_only_gmv(alpha={alpha:g})"
    return rule


def equal_weight():
    def rule(window):
        n = window.shape[1]
        return np.full(n, 1.0 / n)
    rule.__name__ = "equal_weight"
    return rule


def ledoit_wolf_gmv():
    """GMV on the Ledoit–Wolf shrinkage covariance (shrinks Σ̂ towards a scaled identity)."""
    def rule(window):
        return gmv_weights(LedoitWolf().fit(window).covariance_)[0]
    rule.__name__ = "ledoit_wolf_gmv"
    return rule


# ---------------------------------------------------------------- backtest

@dataclass
class BacktestResult:
    daily: pd.Series            # out-of-sample daily portfolio returns (after costs, if any)
    weights: pd.DataFrame       # target weights at each rebalance date
    turnover: pd.Series         # Σ|w_target − w_drifted| at each rebalance (NaN for the first)
    in_sample_vol: pd.Series    # annualized vol of the chosen w on its own estimation window
    T: int
    step: int


def rebalance_positions(n_days, T, step=21):
    # row indices of the rebalance dates: T, T + step, T + 2·step, ...
    return list(range(T, n_days, step))


def run_backtest(returns, weight_fn, T, step=21, cost_bps=0.0):
    """Rolling backtest of `weight_fn` on a (days x assets) return DataFrame."""
    R = returns.to_numpy(dtype=float)
    dates, n_days = returns.index, R.shape[0]
    positions = rebalance_positions(n_days, T, step)

    daily = np.full(n_days, np.nan)
    weights, turnover, in_vol = [], [], []
    w_drifted = None
    for j, t in enumerate(positions):
        window = R[t - T:t]                     # strictly before day t
        w = np.asarray(weight_fn(window), dtype=float)
        weights.append(w)
        turnover.append(np.nan if w_drifted is None else np.abs(w - w_drifted).sum())
        in_vol.append(np.std(window @ w, ddof=1) * np.sqrt(TRADING_DAYS))

        end = positions[j + 1] if j + 1 < len(positions) else n_days
        growth = np.cumprod(1.0 + R[t:end], axis=0)      # value of 1 unit of each asset
        value = growth @ w                               # portfolio value, starting from 1
        daily[t:end] = value / np.r_[1.0, value[:-1]] - 1.0
        holdings = w * growth[-1]
        w_drifted = holdings / holdings.sum()

    rebal_dates = dates[positions]
    result = BacktestResult(
        daily=pd.Series(daily[T:], index=dates[T:], name="return"),
        weights=pd.DataFrame(weights, index=rebal_dates, columns=returns.columns),
        turnover=pd.Series(turnover, index=rebal_dates, name="turnover"),
        in_sample_vol=pd.Series(in_vol, index=rebal_dates, name="in_sample_vol"),
        T=T, step=step,
    )
    return apply_costs(result, cost_bps) if cost_bps else result


def apply_costs(result, cost_bps):
    """Subtract cost_bps · 1e-4 · turnover on each rebalance day (the first has no turnover)."""
    cost = (cost_bps * 1e-4 * result.turnover.fillna(0.0)).reindex(result.daily.index, fill_value=0.0)
    return BacktestResult(result.daily - cost, result.weights, result.turnover,
                          result.in_sample_vol, result.T, result.step)


# ---------------------------------------------------------------- metrics

def max_drawdown(daily):
    wealth = (1.0 + daily).cumprod()
    return float((wealth / wealth.cummax() - 1.0).min())


def performance(result, start=None, end=None):
    """Out-of-sample metrics on [start, end] (dates as strings; None = open end).

    vol and Sharpe use the arithmetic mean and std of daily returns, annualized with 252 days;
    `return` is the annualized geometric return; rf = 0.
    """
    r = result.daily.loc[start:end]
    rebal = result.weights.loc[start:end]
    vol = r.std(ddof=1) * np.sqrt(TRADING_DAYS)
    return {
        "vol": vol,
        "return": (1.0 + r).prod() ** (TRADING_DAYS / len(r)) - 1.0,
        "sharpe": r.mean() * TRADING_DAYS / vol,
        "max_drawdown": max_drawdown(r),
        "turnover": result.turnover.loc[start:end].mean(),
        "max_abs_w": rebal.abs().max(axis=1).mean(),
        "short_sum": rebal.clip(upper=0.0).sum(axis=1).mean(),
        "in_sample_vol": result.in_sample_vol.loc[start:end].mean(),
        "days": len(r),
    }


def run_grid(returns, rules, Ts, step=21):
    """Run every rule for every T. Returns {(name, T): BacktestResult}."""
    return {(name, T): run_backtest(returns, rule, T, step) for name, rule in rules.items() for T in Ts}


def summarize(results, start=None, end=None, cost_bps=0.0):
    """Tidy table of `performance` for every (name, T) in `results`."""
    rows = []
    for (name, T), res in results.items():
        res = apply_costs(res, cost_bps) if cost_bps else res
        rows.append({"strategy": name, "T": T, **performance(res, start, end)})
    return pd.DataFrame(rows)
