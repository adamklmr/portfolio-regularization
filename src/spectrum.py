"""Marchenko–Pastur comparison of the sample spectrum (notebook 01, issue #12).

For T observations of n independent variables with variance σ² (pure noise), the eigenvalues of the
sample covariance spread out, for n, T → ∞ with q = n/T < 1, over the interval [λ−, λ+] with the
Marchenko–Pastur density

    f(x) = √((λ+ − x)(x − λ−)) / (2π σ² q x),     λ± = σ² (1 ± √q)².

We compare it with the eigenvalues of sample **correlation** matrices (σ² = 1, the volatilities
removed by the diagonal scaling of notebook 02), so the noise prediction has no free parameter.
"""
import numpy as np

from .solvers import precondition_diagonal, sample_cov


def mp_edges(q, sigma2=1.0):
    """Edges (λ−, λ+) of the Marchenko–Pastur law for q = n/T."""
    return sigma2 * (1 - np.sqrt(q)) ** 2, sigma2 * (1 + np.sqrt(q)) ** 2


def mp_density(x, q, sigma2=1.0):
    """Marchenko–Pastur density at x (zero outside [λ−, λ+]); q = n/T < 1."""
    x = np.asarray(x, float)
    lo, hi = mp_edges(q, sigma2)
    inside = (x > lo) & (x < hi)
    out = np.zeros_like(x)
    xi = x[inside]
    out[inside] = np.sqrt((hi - xi) * (xi - lo)) / (2 * np.pi * sigma2 * q * xi)
    return out


def correlation_eigenvalues(R):
    """Eigenvalues (ascending) of the sample correlation matrix of a (T x n) return window."""
    C, _ = precondition_diagonal(sample_cov(R))
    return np.linalg.eigvalsh(C)


def pooled_correlation_eigenvalues(returns, T, step=None):
    """Correlation eigenvalues of consecutive T-day windows (non-overlapping by default), stacked.

    Returns an array (n_windows, n). One window gives only n = 45 eigenvalues; pooling the ~50
    windows of the sample gives a histogram smooth enough to compare with the MP density.
    """
    R = np.asarray(returns)
    step = T if step is None else step
    starts = range(0, R.shape[0] - T + 1, step)
    return np.array([correlation_eigenvalues(R[s:s + T]) for s in starts])
