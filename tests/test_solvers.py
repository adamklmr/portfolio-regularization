"""Checks of the GMV solvers (issues #17, #19, #20, #21, #22, #27).

Run from the repo root:  python -m pytest -q
"""
import numpy as np
import pytest

from src import course_reference as course
from src.data import DATA_DIR, estimation_window, load_returns, returns_path
from src.solvers import (conjugate_gradient, gmv_kkt, gmv_weights, heavy_ball, heavy_ball_params,
                         precondition_diagonal, projected_gradient, regularize, restricted_eigenvalues,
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


# ---------------------------------------------------------------- #20 #21 #22 solver extras

def budget_projector(n):
    # Π = I − 11ᵀ/n: orthogonal projector onto 1⊥
    return np.eye(n) - np.ones((n, n)) / n


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("method", ["exact", "heavy_ball", "precond_pgd", "precond_hb"])
def test_new_solvers_reach_closed_form(Sigma, alpha, method):
    rho = rho_from_alpha(Sigma, alpha)
    w_cf, lam_cf = gmv_weights(Sigma, rho)
    res = {"exact": lambda: projected_gradient(Sigma, rho, tol=1e-10, step="exact"),
           "heavy_ball": lambda: heavy_ball(Sigma, rho, tol=1e-10),
           "precond_pgd": lambda: projected_gradient(Sigma, rho, tol=1e-10, precondition=True),
           "precond_hb": lambda: heavy_ball(Sigma, rho, tol=1e-10, precondition=True)}[method]()
    assert res.converged
    assert np.allclose(res.w, w_cf, atol=1e-6)
    assert res.lam == pytest.approx(lam_cf, rel=1e-8)
    assert res.w.sum() == pytest.approx(1.0, abs=1e-12)


def test_exact_line_search_matches_lecture_on_projected_matrix(Sigma):
    # error e = w − w* follows the lecture's unconstrained steepest descent on ΠAΠ (Π A w* = λΠ1 = 0)
    rho = rho_from_alpha(Sigma, 0.1)
    A = regularize(Sigma, rho)
    n = A.shape[0]
    w_star, _ = gmv_weights(Sigma, rho)
    Pi = budget_projector(n)
    k = 50
    ours = projected_gradient(Sigma, rho, step="exact", tol=0.0, max_iter=k, w_ref=w_star)
    path = course.gradient_descent(Pi @ A @ Pi, np.zeros(n), np.full(n, 1 / n) - w_star, n_steps=k)
    assert len(path) == k + 1
    assert np.allclose(ours.errors, np.linalg.norm(path, axis=1), rtol=1e-8, atol=1e-14)


def test_heavy_ball_matches_lecture_on_projected_matrix(Sigma):
    rho = rho_from_alpha(Sigma, 0.1)
    A = regularize(Sigma, rho)
    n = A.shape[0]
    w_star, _ = gmv_weights(Sigma, rho)
    ev = restricted_eigenvalues(A)
    eta, beta = heavy_ball_params(ev[0], ev[-1])
    k = 100
    ours = heavy_ball(Sigma, rho, tol=0.0, max_iter=k, w_ref=w_star)
    path = course.heavy_ball(budget_projector(n) @ A @ budget_projector(n), np.full(n, 1 / n) - w_star, eta, beta, k)
    assert np.allclose(ours.errors, np.linalg.norm(path, axis=1), rtol=1e-8, atol=1e-14)


@pytest.mark.parametrize("kappa", [10, 100, 1000])
def test_heavy_ball_params_match_lecture_tuned(kappa):
    _, eta, beta = course.tuned(kappa)
    assert heavy_ball_params(1.0, float(kappa)) == pytest.approx((eta, beta), rel=1e-14)


def test_heavy_ball_diverging_step_stops():
    S = synthetic_cov()
    ev = restricted_eigenvalues(S)
    res = heavy_ball(S, 0.0, eta=3 / ev[-1], beta=0.0)       # η > 2/L: plain gradient step diverges
    assert not res.converged and res.iterations < 1000


def test_unknown_step_rule_raises():
    with pytest.raises(ValueError):
        projected_gradient(synthetic_cov(), 0.0, step="armijo")


def test_precondition_gives_correlation_matrix(Sigma):
    Q, p = precondition_diagonal(Sigma)
    sd = np.sqrt(np.diag(Sigma))
    assert np.allclose(np.diag(Q), 1.0)
    assert np.allclose(Q, Sigma / np.outer(sd, sd), rtol=1e-12)
    assert np.allclose(p, 1 / sd)
    # restricted spectrum on p⊥ lies inside the full spectrum (interlacing)
    ev, ev_r = np.linalg.eigvalsh(Q), restricted_eigenvalues(Q, p)
    assert ev[0] - 1e-12 <= ev_r[0] and ev_r[-1] <= ev[-1] + 1e-12


def test_iteration_ordering_on_real_window():
    S = real_cov()
    rho = 0.0
    pgd = projected_gradient(S, rho).iterations
    assert projected_gradient(S, rho, step="exact").iterations < pgd
    assert 10 * heavy_ball(S, rho).iterations < pgd
    assert conjugate_gradient(S, rho).iterations < heavy_ball(S, rho).iterations
