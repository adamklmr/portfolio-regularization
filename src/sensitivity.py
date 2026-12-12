"""Sensitivity of the GMV weights to perturbations of the data (notebook 03).

- parametric bootstrap: new samples of T returns from N(0, Σ̂), re-estimate, re-solve;
- window shift: move the estimation window by a few days and compare the weights;
- iid bootstrap diagnostics: why resampling days makes Σ̂ singular when T is close to n;
- synthetic oracle: on the lecture 5 factor model the true Σ is known, so the estimation error
  and the exact out-of-sample variance of every estimated portfolio can be computed.
"""
import numpy as np
import pandas as pd

from .solvers import gmv_weights, rho_from_alpha, sample_cov


def _gmv(S, rho):
    return gmv_weights(S, rho)[0]


def _weights_for_alphas(S, alphas, scale, solver=None):
    # solver(S, rho) -> w; default: ridge GMV (closed form). Notebook 05 passes the long-only solver.
    solver = solver or _gmv
    return np.array([solver(S, rho_from_alpha(S, a, scale)) for a in alphas])


def weight_stats(W, w_ref):
    """Per-sample statistics of a stack of weight vectors W (samples x n) against w_ref."""
    return {
        "dw": np.linalg.norm(W - w_ref, axis=1),          # ‖Δw‖₂
        "max_abs_w": np.abs(W).max(axis=1),
        "short_sum": np.clip(W, None, 0.0).sum(axis=1),
    }


def parametric_bootstrap(Sigma_hat, T, alphas, n_boot=200, seed=0, scale="mean", solver=None):
    """Weights from n_boot re-estimated covariances. Returns an array (n_boot, len(alphas), n).

    Each replication draws T returns from N(0, Σ̂), estimates S_b and solves the ridge GMV with
    ρ = α · s(S_b) (the scale is re-estimated too, as it would be in practice). `solver(S, rho) -> w`
    replaces the ridge GMV (e.g. the long-only barrier solver).
    """
    rng = np.random.default_rng(seed)
    n = Sigma_hat.shape[0]
    ev, V = np.linalg.eigh(Sigma_hat)
    root = V * np.sqrt(np.clip(ev, 0.0, None))         # Σ̂ = root rootᵀ, also for a singular Σ̂
    W = np.empty((n_boot, len(alphas), n))
    for b in range(n_boot):
        X = rng.normal(size=(T, n)) @ root.T
        W[b] = _weights_for_alphas(sample_cov(X), alphas, scale, solver)
    return W


def window_shift(returns, T, end, alphas, shifts=range(1, 21), scale="mean", solver=None):
    """Weights on the base window (T days up to `end`) and on windows shifted back by `shifts` days.

    Returns (w_base (len(alphas), n), W_shifted (len(shifts), len(alphas), n)).
    """
    R = returns.loc[:end].to_numpy()
    base = _weights_for_alphas(sample_cov(R[-T:]), alphas, scale, solver)
    shifted = np.array([_weights_for_alphas(sample_cov(R[-T - k:-k]), alphas, scale, solver) for k in shifts])
    return base, shifted


def iid_bootstrap_rank(R, n_boot=1000, seed=0):
    """Distinct days and rank of Σ̂ when the T rows of R are resampled with replacement."""
    rng = np.random.default_rng(seed)
    R = np.asarray(R)
    T, n = R.shape
    rows = []
    for _ in range(n_boot):
        idx = rng.integers(0, T, size=T)
        rows.append({"distinct_days": len(np.unique(idx)),
                     "rank": np.linalg.matrix_rank(sample_cov(R[idx]))})
    return pd.DataFrame(rows)


def synthetic_oracle(model, T, alphas, n_samples=100, seed=1, scale="mean"):
    """Ridge GMV on fresh samples of a synthetic factor model, judged against its true Σ.

    For each sample and α (ρ = α · s(Σ̂)): ‖ŵ − w_true‖, the true variance ŵᵀΣ_true ŵ (the exact
    out-of-sample risk, no backtest noise) relative to the optimum w_trueᵀΣ_true w_true, and the
    in-sample variance ŵᵀΣ̂ŵ. α = 0 is skipped when T ≤ n (Σ̂ is singular). Returns a long DataFrame.
    """
    Sigma_true = model.covariance()
    w_true, var_true = gmv_weights(Sigma_true)
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_samples):
        S = sample_cov(model.sample(T, rng))
        for a in alphas:
            if a == 0 and T <= model.n:
                continue
            w, _ = gmv_weights(S, rho_from_alpha(S, a, scale))
            rows.append({"sample": s, "alpha": a,
                         "error": np.linalg.norm(w - w_true),
                         "true_var_ratio": (w @ Sigma_true @ w) / var_true,
                         "in_sample_var_ratio": (w @ S @ w) / var_true,
                         "max_abs_w": np.abs(w).max()})
    df = pd.DataFrame(rows)
    df.attrs["w_true"], df.attrs["var_true"] = w_true, var_true
    return df
