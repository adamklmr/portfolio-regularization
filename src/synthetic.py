"""Synthetic factor-model returns, starting from the 100-asset portfolio of lecture 5.

Lecture 5 (05.ipynb, "a portfolio with 100 assets") generates n assets over T periods:

    R = 0.02 · F B + 0.3 · E + 0.01,   F (T x 3), B (3 x n), E (T x n) standard normal,

so the true covariance of one row is Σ_true = 0.0004 · BᵀB + 0.09 · I. With seed 0 and the
default sizes `lecture5_synthetic` reproduces the lecture's data exactly (draw order F, B, E).

`FactorModel` generalizes it: any factor scale and one idiosyncratic volatility per asset
(the lecture model has the same 0.3 for all assets, which makes its GMV portfolio almost 1/n).
"""
from dataclasses import dataclass

import numpy as np

LECTURE_FACTOR_SCALE = 0.02
LECTURE_NOISE_SCALE = 0.3
LECTURE_MEAN_RETURN = 0.01


@dataclass
class FactorModel:
    B: np.ndarray                 # factor loadings (k x n)
    factor_scale: float           # volatility scale of the factor part
    idio_vols: np.ndarray         # idiosyncratic volatility of each asset (n,)
    mean: float = 0.0

    @property
    def n(self):
        return self.B.shape[1]

    def covariance(self):
        """Σ_true = factor_scale² · BᵀB + diag(idio_vols²)."""
        return self.factor_scale**2 * self.B.T @ self.B + np.diag(self.idio_vols**2)

    def sample(self, T, rng):
        """T fresh periods of returns (T x n)."""
        F = rng.normal(size=(T, self.B.shape[0]))
        E = rng.normal(size=(T, self.n))
        return self.factor_scale * F @ self.B + E * self.idio_vols + self.mean


def lecture5_synthetic(seed=0, n=100, T=60):
    """(R, model): the lecture 5 data set (exactly) and its factor model."""
    rng = np.random.default_rng(seed)
    F = rng.normal(size=(T, 3))
    B = rng.normal(size=(3, n))
    R = LECTURE_FACTOR_SCALE * F @ B + LECTURE_NOISE_SCALE * rng.normal(size=(T, n)) + LECTURE_MEAN_RETURN
    model = FactorModel(B, LECTURE_FACTOR_SCALE, np.full(n, LECTURE_NOISE_SCALE), LECTURE_MEAN_RETURN)
    return R, model


def heterogeneous_model(seed=42, n=100, k=3, factor_scale=0.1, vol_range=(0.15, 0.45)):
    """A variant with stronger factors and idiosyncratic volatilities spread over vol_range.

    Its GMV portfolio is far from 1/n, so shrinking all the way to 1/n is no longer optimal.
    """
    rng = np.random.default_rng(seed)
    B = rng.normal(size=(k, n))
    vols = np.sort(rng.uniform(*vol_range, size=n))
    return FactorModel(B, factor_scale, vols)
