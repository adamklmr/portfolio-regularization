"""Rolling out-of-sample backtest (for the 04_backtest notebook).

Plan: T = 60 / 90 / 120 day estimation window, monthly (21-day) rebalancing;
compare ρ = 0, several ρ values, 1/n and Ledoit–Wolf. Metrics: realized volatility,
turnover, Sharpe ratio, maximum drawdown.
"""
