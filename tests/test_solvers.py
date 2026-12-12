"""Checks of the GMV solvers (issues #17, #19, #27).

Run from the repo root:  python -m pytest -q
"""
import numpy as np
import pytest

from src import course_reference as course
from src.data import DATA_DIR, estimation_window, load_returns, returns_path
from src.solvers import (conjugate_gradient, gmv_kkt, gmv_weights, projected_gradient, regularize,
                         rho_from_alpha, sample_cov, steps_to_relative)


def synthetic_cov(n=30, T=60, seed=0):
    # small factor-model covariance, like the lecture 5 generator (3 common factors), T > n so Σ̂ ≻ 0
    rng = np.random.default_rng(seed)
    F = rng.normal(size=(T, 3))
    R = 0.02 * F @ rng.normal(size=(3, n)) + 0.3 * rng.normal(size=(T, n)) + 0.01
    return sample_cov(R)


def real_cov():
    if not returns_path().exists():
        pytest.skip(f"no cached returns in {DATA_DIR}")
    return sample_cov(estimation_window(load_returns(), 60, "2026-10-30"))


@pytest.fixture(params=["synthetic", "real"])
def Sigma(request):
    return synthetic_cov() if request.param == "synthetic" else real_cov()


ALPHAS = [0.0, 0.1, 1.0]


# ---------------------------------------------------------------- #27 gradient check

@pytest.mark.parametrize("alpha", ALPHAS)
def test_analytic_gradient_matches_central_differences(Sigma, alpha):
    A = regularize(Sigma, rho_from_alpha(Sigma, alpha))
    n = A.shape[0]
    f = lambda w: 0.5 * w @ A @ w
    rng = np.random.default_rng(1)
    for _ in range(3):
        w = 1 / n + 0.1 * rng.normal(size=n)
        w /= w.sum()
        g = A @ w
        assert np.linalg.norm(course.grad(f, w) - g) <= 1e-6 * np.linalg.norm(g)


# ---------------------------------------------------------------- solver agreement

@pytest.mark.parametrize("alpha", ALPHAS)
def test_all_solvers_agree(Sigma, alpha):
    rho = rho_from_alpha(Sigma, alpha)
    w_cf, lam_cf = gmv_weights(Sigma, rho)
    w_kkt, lam_kkt = gmv_kkt(Sigma, rho)
    pg = projected_gradient(Sigma, rho, tol=1e-10)
    cg = conjugate_gradient(Sigma, rho, tol=1e-10)

    assert pg.converged and cg.converged
    assert np.allclose(w_kkt, w_cf, atol=1e-12)
    assert np.allclose(pg.w, w_cf, atol=1e-6)
    assert np.allclose(cg.w, w_cf, atol=1e-8)
    for lam in (lam_kkt, pg.lam, cg.lam):
        assert lam == pytest.approx(lam_cf, rel=1e-8)
    for w in (w_cf, w_kkt, pg.w, cg.w):
        assert w.sum() == pytest.approx(1.0, abs=1e-12)
    assert lam_cf == pytest.approx(w_cf @ regularize(Sigma, rho) @ w_cf, rel=1e-10)


# ---------------------------------------------------------------- #19 lecture cross-check

@pytest.mark.parametrize("alpha", ALPHAS)
def test_budget_portfolio_matches_and_multiplier_sign(Sigma, alpha):
    rho = rho_from_alpha(Sigma, alpha)
    A = regularize(Sigma, rho)
    w_cf, lam_cf = gmv_weights(Sigma, rho)
    w_bp, v = course.budget_portfolio(A, np.zeros(A.shape[0]), gamma=0)
    assert np.allclose(w_bp, w_cf, atol=1e-10)
    assert v == pytest.approx(-lam_cf, rel=1e-8)          # lectures 5–6: v = −λ*


@pytest.mark.parametrize("alpha", ALPHAS)
def test_lecture_cg_matches_ours(Sigma, alpha):
    rho = rho_from_alpha(Sigma, alpha)
    A = regularize(Sigma, rho)
    n = A.shape[0]
    tol = 1e-8
    path = course.cg(A, -np.ones(n), np.zeros(n), n_steps=10_000, tol=tol * np.sqrt(n))
    ours = conjugate_gradient(Sigma, rho, tol=tol)
    assert len(path) - 1 == ours.iterations             # same algorithm, same (rescaled) tolerance
    assert np.allclose(path[-1] / path[-1].sum(), ours.w, atol=1e-12)


def test_shadow_price(Sigma):
    rho = rho_from_alpha(Sigma, 0.1)
    A = regularize(Sigma, rho)
    _, lam = gmv_kkt(Sigma, rho)
    h = 1e-4
    V = lambda b: 0.5 * (w := gmv_kkt(Sigma, rho, budget=b)[0]) @ A @ w
    assert (V(1 + h) - V(1 - h)) / (2 * h) == pytest.approx(lam, rel=1e-6)


# ---------------------------------------------------------------- #17 course stopping rule

def test_steps_to_relative_matches_course_steps_to(Sigma):
    rho = rho_from_alpha(Sigma, 0.1)
    w_star, _ = gmv_weights(Sigma, rho)
    n = Sigma.shape[0]
    A = regularize(Sigma, rho)
    path = course.cg(A, -np.ones(n), np.zeros(n), tol=1e-12)
    w_path = np.array([np.full(n, 1 / n)] + [x / x.sum() for x in path[1:]])   # x0 = 0 has no direction yet
    errors = np.linalg.norm(w_path - w_star, axis=1)
    assert steps_to_relative(errors, w_star) == course.steps_to(w_path, w_star)
    assert steps_to_relative(errors, w_star) is not None


def test_steps_to_relative_never_reached():
    assert steps_to_relative([1.0, 0.5, 0.4], np.ones(4), tol=1e-6) is None
