"""Checks of the constrained solvers (milestone 4: #11, #23, #24, #25).

Run from the repo root:  python -m pytest -q
"""
import numpy as np
import pytest

from src.constrained import (kkt_check, log_barrier_long_only, long_only_cvxpy, penalty_method,
                             polish_support)
from src.solvers import gmv_weights, rho_from_alpha, sample_cov

from tests.test_solvers import real_cov, synthetic_cov


@pytest.fixture(params=["synthetic", "real"])
def Sigma(request):
    return synthetic_cov() if request.param == "synthetic" else real_cov()


# ---------------------------------------------------------------- #25 KKT check

LECTURE6_SIGMA = np.diag([1.0, 2.0, 4.0])
LECTURE6_LIN = -np.array([1.0, 2.0, 4.0])          # −γμ with γ = 1
LECTURE6_CANDIDATES = {
    "a": [1 / 3, 1 / 3, 1 / 3], "b": [1, 0, 0], "c": [0, 1 / 2, 1 / 2],
    "d": [-1 / 7, 3 / 7, 5 / 7], "e": [0, 1 / 3, 2 / 3],
}


def test_kkt_check_lecture6_exercise():
    reports = {k: kkt_check(w, LECTURE6_SIGMA, lin=LECTURE6_LIN, zero_tol=0) for k, w in LECTURE6_CANDIDATES.items()}
    assert [k for k, r in reports.items() if r.optimal] == ["e"]
    assert not reports["d"].feasible                   # the unconstrained optimum has a short position
    e = reports["e"]
    assert e.v == pytest.approx(4 / 3)
    assert e.u[0] == pytest.approx(1 / 3)


def test_unconstrained_gmv_is_not_long_only_optimal():
    S = real_cov()
    assert not kkt_check(gmv_weights(S)[0], S).feasible


# ---------------------------------------------------------------- #24 log barrier

@pytest.mark.parametrize("alpha", [0.0, 0.1, 1.0])
def test_barrier_feasible_and_kkt_after_polish(Sigma, alpha):
    rho = rho_from_alpha(Sigma, alpha)
    res = log_barrier_long_only(Sigma, rho)
    assert (res.w > 0).all()
    assert res.w.sum() == pytest.approx(1.0, abs=1e-12)
    assert kkt_check(res.w, Sigma, rho, tol=1e-4).optimal            # O(1/t) accurate
    w_exact = polish_support(Sigma, rho, res.support)
    report = kkt_check(w_exact, Sigma, rho, zero_tol=0, tol=1e-10)
    assert report.optimal
    assert np.abs(res.w - w_exact).max() < 1e-6
    assert res.v == pytest.approx(report.v, rel=1e-5)


def test_barrier_complementarity_is_one_over_t(Sigma):
    res = log_barrier_long_only(Sigma, rho_from_alpha(Sigma, 0.1))
    s = np.trace(Sigma + rho_from_alpha(Sigma, 0.1) * np.eye(len(Sigma))) / len(Sigma)
    for step in res.path:
        np.testing.assert_allclose(step["u"] * step["w"], s / step["t"], rtol=1e-12)


def test_barrier_equals_gmv_when_no_constraint_is_active(Sigma):
    rho = rho_from_alpha(Sigma, 100.0)                  # strong ridge: all weights near 1/n > 0
    w_gmv, lam = gmv_weights(Sigma, rho)
    assert (w_gmv > 0).all()
    res = log_barrier_long_only(Sigma, rho)
    assert np.abs(res.w - w_gmv).max() < 1e-6
    assert res.v == pytest.approx(-lam, rel=1e-5)      # lecture convention v = −λ*


@pytest.mark.parametrize("alpha", [0.0, 0.1])
def test_barrier_matches_cvxpy(Sigma, alpha):
    pytest.importorskip("cvxpy")
    rho = rho_from_alpha(Sigma, alpha)
    w_bar = polish_support(Sigma, rho, log_barrier_long_only(Sigma, rho).support)
    assert np.abs(long_only_cvxpy(Sigma, rho) - w_bar).max() < 1e-5


# ---------------------------------------------------------------- #23 penalty method

def test_penalty_method_converges_like_one_over_c():
    S = synthetic_cov()
    rho = rho_from_alpha(S, 1.0)
    rows, w_star, lam = penalty_method(S, rho, [1, 10, 100, 1000], n_steps=20_000)
    errors = np.array([r["error"] for r in rows])
    np.testing.assert_allclose(errors[1:] / errors[:-1], 0.1, rtol=0.05)      # error ∝ 1/c
    assert rows[-1]["v_c"] == pytest.approx(-lam, rel=1e-3)                   # v_c → v = −λ*
    kappas = [r["kappa"] for r in rows]
    assert all(k2 > 5 * k1 for k1, k2 in zip(kappas, kappas[1:]))              # κ grows ~ linearly in c
    # (a warm start is not always faster here: the cold start 1/n is feasible, the previous w_c is not)
    for r in rows:
        assert r["CG steps"] is not None and r["CG steps"] <= len(S) + 5      # CG barely notices the penalty
