"""Checks of the Marchenko–Pastur helpers (issue #12).

Run from the repo root:  python -m pytest -q
"""
import numpy as np
import pytest

from src.spectrum import mp_density, mp_edges, pooled_correlation_eigenvalues


@pytest.mark.parametrize("q", [0.1, 0.5, 0.75])
def test_mp_density_integrates_to_one(q):
    lo, hi = mp_edges(q)
    x = np.linspace(lo, hi, 200_001)
    assert np.trapezoid(mp_density(x, q), x) == pytest.approx(1.0, abs=2e-3)


def test_white_noise_eigenvalues_within_mp_edges():
    rng = np.random.default_rng(0)
    n, T = 45, 600
    ev = pooled_correlation_eigenvalues(rng.normal(size=(5 * T, n)), T)
    lo, hi = mp_edges(n / T)
    assert ev.min() > 0.7 * lo and ev.max() < 1.3 * hi
