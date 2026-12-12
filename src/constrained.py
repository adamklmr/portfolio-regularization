"""Constrained GMV problems: penalty and barrier methods, KKT check (lectures 6–7; milestone 4).

Long-only GMV (issue #11):

    min_w  ½ wᵀAw   s.t.  1ᵀw = 1,  w ≥ 0,      A = Σ̂ + ρI

Sign convention of lectures 6–7:  L = f + v·(1ᵀw − 1) − Σ uᵢwᵢ,  u ≥ 0.
KKT:  Aw + v·1 − u = 0,  u ≥ 0,  uᵢwᵢ = 0.  On the budget alone (no active wᵢ ≥ 0) this is
Aw = −v·1, so v = −λ* in our convention (notebook 02, Section 2).

- kkt_check             : lecture 6 test of a candidate portfolio (#25)
- penalty_method        : quadratic penalty for the budget, c → ∞ (lecture 7, Section 1; #23)
- log_barrier_long_only : log barrier for w ≥ 0, Newton on the budget hyperplane (lecture 7, Section 2; #24)
- polish_support        : exact solution on a guessed support (equality-only GMV on those assets)
- long_only_cvxpy       : reference solution with cvxpy (verification only; #11)

Scale: the penalty and barrier methods work internally with A/s, s = tr(A)/n, so that c, t and the
tolerances do not depend on the units of the returns (daily variances are about 1e-4). Scaling the
objective does not change w*; multipliers are reported in the original units (times s).
"""
from dataclasses import dataclass, field

import numpy as np

from . import course_reference as course
from .solvers import gmv_weights, regularize


def _scaled(Sigma, rho):
    A = regularize(Sigma, rho)
    s = np.trace(A) / A.shape[0]
    return A / s, s


# ---------------------------------------------------------------- #25 KKT check (lecture 6)

@dataclass
class KKTReport:
    feasible: bool              # 1ᵀw = 1 and w ≥ 0 (up to tolerances)
    optimal: bool               # feasible, stationary on the support and u ≥ 0 off it
    v: float                    # budget multiplier (lecture convention, = −λ)
    u: np.ndarray               # multipliers of wᵢ ≥ 0 (0 on the support)
    support: np.ndarray         # boolean mask wᵢ > zero_tol
    stationarity: float         # spread of (∇f)ᵢ on the support, relative to max|∇f|
    budget_error: float         # |1ᵀw − 1|


def kkt_check(w, Sigma, rho=0.0, lin=None, zero_tol=1e-6, tol=1e-6):
    """Is w optimal for  min ½wᵀAw + linᵀw  s.t. 1ᵀw = 1, w ≥ 0 ?  (lecture 6 procedure)

    1. feasibility: 1ᵀw = 1 and wᵢ ≥ 0 (wᵢ ≥ −zero_tol);
    2. on the support (wᵢ > zero_tol): uᵢ = 0, so (∇f)ᵢ = −v for all of them; v is their mean and
       their spread is reported as the stationarity residual;
    3. off the support: uᵢ = (∇f)ᵢ + v;
    4. optimal iff feasible, stationary and all uᵢ ≥ 0 (convex problem: KKT is sufficient).

    Tolerances are relative to max|∇f|. `lin` = −γμ gives the lecture's mean-variance objective.
    """
    w = np.asarray(w, float)
    g = regularize(Sigma, rho) @ w + (0.0 if lin is None else np.asarray(lin, float))
    scale = np.abs(g).max()
    support = w > zero_tol
    budget_error = abs(w.sum() - 1.0)
    feasible = budget_error <= 1e-8 and bool((w >= -zero_tol).all())

    v = -g[support].mean() if support.any() else 0.0
    stationarity = (g[support].max() - g[support].min()) / scale if support.any() else 0.0
    u = np.where(support, 0.0, g + v)
    optimal = feasible and stationarity <= tol and bool((u >= -tol * scale).all())
    return KKTReport(feasible, optimal, float(v), u, support, float(stationarity), float(budget_error))


# ---------------------------------------------------------------- #23 penalty method (lecture 7)

def penalty_method(Sigma, rho, cs, n_steps=100_000, course_tol=1e-6):
    """Quadratic penalty for the budget:  min q_c(w) = ½wᵀ(A/s)w + c·(1ᵀw − 1)²  for increasing c.

    q_c is an unconstrained quadratic with Q_c = A/s + 2c·11ᵀ and linear term −2c·1. For each c:
    - w_c from a direct solve of Q_c w = 2c·1,
    - its distance to the constrained solution w* and the violation h(w_c) = 1ᵀw_c − 1,
    - the multiplier estimate v_c = 2c·h(w_c)·s (→ v = −λ*, lecture convention),
    - κ(Q_c), and the steps (course rule, relative tolerance course_tol) of steepest descent with
      exact line search (lecture 7 `gradient_descent`) from a cold start (1/n) and from a warm
      start (the previous w_c), and of CG (lecture 5 `cg`) from the cold start.
    Returns (rows, w_star, lam_star): one dict per c.
    """
    A_s, s = _scaled(Sigma, rho)
    n = A_s.shape[0]
    ones = np.ones(n)
    w_star, lam_star = gmv_weights(Sigma, rho)
    w_cold = np.full(n, 1.0 / n)
    w_prev = w_cold
    rows = []
    for c in cs:
        Q = A_s + 2 * c * np.outer(ones, ones)
        b = -2 * c * ones                                            # q_c = ½wᵀQw + bᵀw + c
        w_c = np.linalg.solve(Q, -b)
        h = w_c.sum() - 1.0
        cold = course.gradient_descent(Q, b, w_cold, n_steps=n_steps)
        warm = course.gradient_descent(Q, b, w_prev, n_steps=n_steps)
        cg_path = course.cg(Q, b, w_cold, tol=1e-12)
        ev = np.linalg.eigvalsh(Q)
        rows.append({
            "c": c,
            "error": np.linalg.norm(w_c - w_star),
            "h": h,
            "v_c": 2 * c * h * s,
            "kappa": ev[-1] / ev[0],
            "steps cold": course.steps_to(cold, w_c, tol=course_tol),
            "steps warm": course.steps_to(warm, w_c, tol=course_tol),
            "CG steps": course.steps_to(cg_path, w_c, tol=course_tol),
        })
        w_prev = w_c
    return rows, w_star, lam_star


# ---------------------------------------------------------------- #24 log barrier (lecture 7)

@dataclass
class BarrierResult:
    w: np.ndarray               # final weights (strictly positive, 1ᵀw = 1)
    u: np.ndarray               # multipliers of wᵢ ≥ 0: uᵢ = s/(t·wᵢ), original units
    v: float                    # budget multiplier (lecture convention), original units
    t: float                    # final barrier parameter
    newton_steps: int           # Newton steps over all t
    support: np.ndarray         # assets judged inactive (wᵢ > uᵢ in scaled units, i.e. wᵢ > 1/√t)
    path: list = field(default_factory=list)   # per t: dict(t, w, u, newton, gap)


def _newton_direction(A_s, w, t):
    # Newton step on {1ᵀw = 1}: [[H, 1], [1ᵀ, 0]] [d, ν] = [−g, 0],  H = A + diag(1/(t w²))
    n = w.size
    g = A_s @ w - 1.0 / (t * w)
    K = np.empty((n + 1, n + 1))
    K[:n, :n] = A_s + np.diag(1.0 / (t * w * w))
    K[:n, n] = K[n, :n] = 1.0
    K[n, n] = 0.0
    sol = np.linalg.solve(K, np.r_[-g, 0.0])
    return g, sol[:n], sol[n]


def log_barrier_long_only(Sigma, rho=0.0, t0=1.0, mu=10.0, gap_tol=1e-9, newton_tol=1e-14,
                          max_newton=100, record_path=True):
    """Long-only GMV by the log-barrier method (lecture 7, Section 2):

        min_w  r_t(w) = ½wᵀ(A/s)w − (1/t)·Σ log wᵢ   s.t.  1ᵀw = 1,   t = t0, μ·t0, μ²·t0, …

    - Start: 1/n, strictly feasible. Every iterate stays strictly positive.
    - Inner solver: Newton's method on the budget hyperplane (lecture 2), the step from the KKT
      system of the quadratic model (lecture 5); the step is cut to 0.99 of the distance to the
      boundary wᵢ = 0 and then backtracked (Armijo). Stop when the Newton decrement² / 2 < newton_tol.
    - Outer: t ← μ·t until the duality gap n/t < gap_tol (scaled units).
    - Multipliers: uᵢ = 1/(t·wᵢ) > 0, so uᵢwᵢ = 1/t (approximate complementarity);
      v = ν of the last Newton system. Both are returned in the original units (times s).
    - Support: since uᵢwᵢ = 1/t, an asset is judged active (wᵢ = 0 in the limit) when uᵢ > wᵢ in
      scaled units, i.e. wᵢ < 1/√t; `polish_support` then gives the exact solution on that support.
    """
    A_s, s = _scaled(Sigma, rho)
    n = A_s.shape[0]
    w = np.full(n, 1.0 / n)
    t = t0
    total = 0
    path = []
    r = lambda w, t: 0.5 * w @ A_s @ w - np.log(w).sum() / t

    while True:
        steps = 0
        for _ in range(max_newton):
            g, d, nu = _newton_direction(A_s, w, t)
            decrement2 = -(g @ d)
            if decrement2 / 2 <= newton_tol:
                break
            neg = d < 0
            step = min(1.0, 0.99 * np.min(-w[neg] / d[neg])) if neg.any() else 1.0
            r0 = r(w, t)
            for _ in range(60):                                 # Armijo backtracking
                if r(w + step * d, t) <= r0 - 0.25 * step * decrement2:
                    break
                step *= 0.5
            w = w + step * d
            steps += 1
        total += steps
        if record_path:
            path.append({"t": t, "w": w.copy(), "u": s / (t * w), "newton": steps, "gap": n / t})
        if n / t < gap_tol:
            break
        t *= mu

    _, _, nu = _newton_direction(A_s, w, t)
    return BarrierResult(w, s / (t * w), float(nu * s), t, total, w > 1.0 / np.sqrt(t), path)


def polish_support(Sigma, rho, support):
    """Exact minimizer of ½wᵀAw s.t. 1ᵀw = 1 with wᵢ = 0 off `support` (budget only, shorts allowed).

    This is the GMV of the sub-problem on the support assets (closed form, Cholesky). If the support
    is the true active set of the long-only problem, the result is its exact solution: all weights
    ≥ 0 and all uᵢ ≥ 0 in `kkt_check` (lecture 6: guess the active set, then check KKT).
    """
    support = np.asarray(support, bool)
    w = np.zeros(support.size)
    w[support] = gmv_weights(Sigma[np.ix_(support, support)], rho)[0]
    return w


# ---------------------------------------------------------------- #11 reference solution

def long_only_cvxpy(Sigma, rho=0.0):
    """Long-only GMV with cvxpy (verification only; the course solvers above are the method)."""
    try:
        import cvxpy as cp
    except ImportError as exc:                                      # pragma: no cover
        raise ImportError("cvxpy is needed for this check: pip install cvxpy") from exc
    A_s, _ = _scaled(Sigma, rho)
    n = A_s.shape[0]
    w = cp.Variable(n)
    problem = cp.Problem(cp.Minimize(0.5 * cp.quad_form(w, cp.psd_wrap(A_s))),
                         [cp.sum(w) == 1, w >= 0])
    problem.solve()
    return np.asarray(w.value).ravel()
