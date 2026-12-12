"""Checks of the rolling backtest (#8), the synthetic generator (#18) and the sensitivity helpers (#7)."""
import numpy as np
import pandas as pd
import pytest

from src.backtest import (apply_costs, equal_weight, ledoit_wolf_gmv, long_only_gmv, max_drawdown,
                          performance, rebalance_positions, ridge_gmv, run_backtest)
from src.sensitivity import iid_bootstrap_rank, parametric_bootstrap, synthetic_oracle, weight_stats
from src.solvers import sample_cov
from src.synthetic import heterogeneous_model, lecture5_synthetic


def make_returns(n_days=200, n=5, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    return pd.DataFrame(0.01 * rng.normal(size=(n_days, n)), index=dates, columns=list("ABCDE")[:n])


# ---------------------------------------------------------------- backtest mechanics

def test_rebalance_positions():
    assert rebalance_positions(100, 30, 21) == [30, 51, 72, 93]


@pytest.mark.parametrize("rule", [ridge_gmv(0.0), ridge_gmv(1.0), ledoit_wolf_gmv(), equal_weight(),
                                  long_only_gmv(0.0)])
def test_no_look_ahead(rule):
    returns = make_returns()
    T, step = 40, 21
    base = run_backtest(returns, rule, T, step)
    for k, t in enumerate(rebalance_positions(len(returns), T, step)):
        future_changed = returns.copy()
        future_changed.iloc[t:] *= -3.0          # change the rebalance day and everything after it
        changed = run_backtest(future_changed, rule, T, step)
        np.testing.assert_allclose(changed.weights.iloc[k], base.weights.iloc[k])


def test_buy_and_hold_drift_and_turnover_by_hand():
    dates = pd.bdate_range("2021-01-01", periods=4)
    returns = pd.DataFrame({"A": [0.0, 0.0, 0.10, 0.0], "B": [0.0, 0.0, -0.10, 0.0]}, index=dates)
    res = run_backtest(returns, equal_weight(), T=2, step=1)
    # day 2: 0.5·0.10 + 0.5·(−0.10) = 0, after which the weights drift to (0.55, 0.45)
    assert res.daily.iloc[0] == pytest.approx(0.0)
    # rebalance on day 3 back to (0.5, 0.5): turnover |0.5 − 0.55| + |0.5 − 0.45| = 0.1
    assert res.turnover.iloc[0] != res.turnover.iloc[0]          # NaN: initial allocation not counted
    assert res.turnover.iloc[1] == pytest.approx(0.1)


def test_daily_returns_match_holdings_value():
    returns = make_returns(n_days=80)
    res = run_backtest(returns, ridge_gmv(0.5), T=40, step=20)
    w = res.weights.iloc[0].to_numpy()
    period = returns.iloc[40:60].to_numpy()
    value = np.cumprod(1 + period, axis=0) @ w
    np.testing.assert_allclose((1 + res.daily.iloc[:20]).cumprod().to_numpy(), value)


def test_costs_subtracted_on_rebalance_days():
    returns = make_returns()
    res = run_backtest(returns, ridge_gmv(0.1), T=40, step=21)
    costly = apply_costs(res, 10)
    diff = (res.daily - costly.daily)
    expected = (10e-4 * res.turnover.fillna(0)).reindex(res.daily.index, fill_value=0.0)
    np.testing.assert_allclose(diff.to_numpy(), expected.to_numpy(), atol=1e-15)
    assert run_backtest(returns, ridge_gmv(0.1), T=40, step=21, cost_bps=10).daily.equals(costly.daily)


def test_weights_sum_to_one():
    res = run_backtest(make_returns(), ledoit_wolf_gmv(), T=40)
    np.testing.assert_allclose(res.weights.sum(axis=1), 1.0)


# ---------------------------------------------------------------- metrics

def test_max_drawdown():
    r = pd.Series([0.10, -0.50, 0.20, 0.10])
    # wealth 1.1, 0.55, 0.66, 0.726; peak 1.1 -> trough 0.55
    assert max_drawdown(r) == pytest.approx(-0.5)


def test_performance_annualization():
    res = run_backtest(make_returns(), equal_weight(), T=40)
    m = performance(res)
    r = res.daily
    assert m["vol"] == pytest.approx(r.std(ddof=1) * np.sqrt(252))
    assert m["sharpe"] == pytest.approx(r.mean() * 252 / m["vol"])
    assert m["return"] == pytest.approx((1 + r).prod() ** (252 / len(r)) - 1)
    assert m["short_sum"] == 0.0


# ---------------------------------------------------------------- synthetic data (#18)

def test_lecture5_synthetic_reproduces_lecture_data():
    R, model = lecture5_synthetic(seed=0)
    rng = np.random.default_rng(0)                      # the lecture's generator, verbatim
    F = rng.normal(size=(60, 3))
    R_lecture = 0.02 * F @ rng.normal(size=(3, 100)) + 0.3 * rng.normal(size=(60, 100)) + 0.01
    np.testing.assert_array_equal(R, R_lecture)
    assert np.linalg.matrix_rank(sample_cov(R)) == 59    # T − 1 < n
    np.testing.assert_allclose(model.covariance(), 0.0004 * model.B.T @ model.B + 0.09 * np.eye(100))


def test_factor_model_sample_covariance_converges():
    model = heterogeneous_model(seed=1, n=10)
    X = model.sample(200_000, np.random.default_rng(0))
    np.testing.assert_allclose(np.cov(X, rowvar=False), model.covariance(), atol=2e-3)


def test_synthetic_oracle_skips_alpha_zero_when_singular():
    _, model = lecture5_synthetic()
    df = synthetic_oracle(model, T=60, alphas=[0.0, 0.1], n_samples=2)
    assert set(df["alpha"]) == {0.1}
    assert (df["true_var_ratio"] >= 1.0 - 1e-12).all()   # nothing beats the true optimum


# ---------------------------------------------------------------- sensitivity helpers (#7)

def test_iid_bootstrap_makes_short_windows_singular():
    R = make_returns(n_days=12, n=5).to_numpy()
    ranks = iid_bootstrap_rank(R, n_boot=200)
    assert (ranks["rank"] <= ranks["distinct_days"] - 1).all()


def test_parametric_bootstrap_shapes_and_budget():
    S = sample_cov(make_returns(n_days=60).to_numpy())
    W = parametric_bootstrap(S, T=60, alphas=[0.0, 1.0], n_boot=5)
    assert W.shape == (5, 2, 5)
    np.testing.assert_allclose(W.sum(axis=2), 1.0)
    stats = weight_stats(W[:, 0], W[:, 0].mean(axis=0))
    assert stats["dw"].shape == (5,)


def test_long_only_rule_is_feasible():
    returns = make_returns()
    res = run_backtest(returns, long_only_gmv(0.1), T=40, step=21)
    W = res.weights.to_numpy()
    np.testing.assert_allclose(W.sum(axis=1), 1.0, atol=1e-12)
    assert (W > 0).all()                        # barrier iterates stay strictly positive


def test_sensitivity_solver_hook_default_unchanged():
    S = sample_cov(make_returns(n_days=120).to_numpy())
    alphas = [0.0, 1.0]
    default = parametric_bootstrap(S, 60, alphas, n_boot=5)
    explicit = parametric_bootstrap(S, 60, alphas, n_boot=5,
                                    solver=lambda S_b, rho: __import__("src.solvers", fromlist=["x"]).gmv_weights(S_b, rho)[0])
    np.testing.assert_array_equal(default, explicit)
