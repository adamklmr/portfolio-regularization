"""Solvers and helpers for the ridge-regularized global minimum-variance (GMV) problem

    min_w  ½ wᵀ A w   s.t.  1ᵀw = b,     A = Σ̂ + ρI   (b = 1: fully invested budget)

A is the lectures' Q (f = ½xᵀQx + cᵀx with c = 0 here); L = λ_max, μ = λ_min, κ = L/μ.

Lagrangian:  L(w, λ) = ½ wᵀAw − λ(1ᵀw − b)  ->  Aw = λ1,  1ᵀw = b.
Sign convention: our λ is lecture 4's ν (L = f − ν·h). Lectures 5–6 write L = f + v·h,
so their multiplier is v = −λ*, and their shadow price df*/db = −v equals our λ*.

- gmv_weights        : closed form w* = A⁻¹1 / (1ᵀA⁻¹1) via Cholesky (direct)
- gmv_kkt            : the (n+1) x (n+1) KKT linear system (direct)
- projected_gradient : gradient step + projection onto the budget hyperplane (iterative, ~κ iterations);
                       options: exact line search (#20) and diagonal preconditioning (#22)
- heavy_ball         : projected gradient with momentum, tuned η, β (iterative, ~√κ iterations, #21)
- conjugate_gradient : CG on A x = 1, then w = x / 1ᵀx (iterative, ~√κ iterations)

Two stopping rules are reported (issue #17):
- residual rule (used inside the solvers, needs no w*): relative residual ≤ tol,
- course rule (steps_to_relative, as `steps_to` in lectures 4–5): ‖w_k − w*‖ < tol·‖w*‖.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, cho_solve


# ---------------------------------------------------------------- helpers

def sample_cov(R):
    # R: (T x n) returns -> (n x n) sample covariance
    return np.cov(np.asarray(R), rowvar=False)


def rho_from_alpha(Sigma, alpha, scale="mean"):
    """ρ = α · s(Σ̂), where s is the mean ("mean") or median ("median") variance (median with BTC)."""
    d = np.diag(Sigma)
    s = d.mean() if scale == "mean" else np.median(d)
    return alpha * s


def regularize(Sigma, rho=0.0):
    # A = Σ̂ + ρI
    return Sigma + rho * np.eye(Sigma.shape[0])


def cond_number(Sigma, rho=0.0, tol=1e-12):
    """κ(Σ̂ + ρI) = (λ_max + ρ) / (λ_min + ρ).

    Eigenvalues below tol · λ_max are treated as zero (rounding noise), so for T ≤ n and
    ρ = 0 the result is reliably ∞.
    """
    ev = np.linalg.eigvalsh(Sigma)
    lam_min = ev[0] if ev[0] > tol * ev[-1] else 0.0
    lo = lam_min + rho
    return np.inf if lo <= 0 else (ev[-1] + rho) / lo


def budget_subspace_basis(n, a=None):
    """Orthonormal basis Q (n x (n−1)) of the subspace a⊥ = {d : aᵀd = 0} (default a = 1).

    Feasible directions of the budget constraint live here; projected gradient descent
    effectively runs on the reduced matrix QᵀAQ. With diagonal preconditioning the
    constraint becomes pᵀy = 1, so a = p (issue #22). a must have a nonzero last entry.
    """
    a = np.ones(n) if a is None else np.asarray(a, float)
    # Householder-style construction: the last n−1 columns of a QR of [a, I] span a⊥
    q, _ = np.linalg.qr(np.column_stack([a, np.eye(n)[:, : n - 1]]))
    return q[:, 1:]


def restricted_eigenvalues(A, a=None):
    """Eigenvalues (ascending) of A restricted to a⊥ (default 1⊥), i.e. of QᵀAQ. They interlace those of A."""
    Q = budget_subspace_basis(A.shape[0], a)
    return np.linalg.eigvalsh(Q.T @ A @ Q)


def precondition_diagonal(A):
    """Diagonal scaling of lecture 3: x = Py with P = diag(p), p_i = 1/√A_ii.

    Returns (Ã, p) with Ã = PᵀAP, which has ones on the diagonal. For A = Σ̂ (ρ = 0) Ã is
    the sample correlation matrix. The budget 1ᵀw = 1 becomes pᵀy = 1 in the new variable.
    """
    p = 1.0 / np.sqrt(np.diag(A))
    return A * np.outer(p, p), p


def heavy_ball_params(mu, L):
    """Tuned heavy-ball step and inertia for curvatures in [μ, L] (lecture 3, section 5):

    η = 4 / (√L + √μ)²,   β = ((√κ − 1)/(√κ + 1))²,   κ = L/μ.
    """
    kappa = L / mu
    return 4.0 / (np.sqrt(L) + np.sqrt(mu)) ** 2, ((np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1)) ** 2


# ---------------------------------------------------------------- direct solvers

def gmv_weights(Sigma, rho=0.0):
    """Closed form via Cholesky: (w*, λ*), with λ* = 1 / (1ᵀA⁻¹1) = w*ᵀ A w*.

    Raises LinAlgError if A is not positive definite (e.g. T ≤ n and ρ = 0).
    """
    n = Sigma.shape[0]
    x = cho_solve(cho_factor(regularize(Sigma, rho)), np.ones(n))
    lam = 1.0 / x.sum()
    return lam * x, lam


def gmv_kkt(Sigma, rho=0.0, budget=1.0):
    """Solve the KKT system  [[A, 1], [1ᵀ, 0]] @ [w, −λ] = [0, b]  directly.

    Returns (w*, λ*). The matrix is symmetric but indefinite, so a general LU solve is used.
    """
    n = Sigma.shape[0]
    ones = np.ones(n)
    K = np.block([[regularize(Sigma, rho), ones[:, None]],
                  [ones[None, :], np.zeros((1, 1))]])
    rhs = np.zeros(n + 1)
    rhs[n] = budget
    sol = np.linalg.solve(K, rhs)
    return sol[:n], -sol[n]


# ---------------------------------------------------------------- iterative solvers

@dataclass
class IterResult:
    w: np.ndarray                 # final weights
    lam: float                    # multiplier estimate λ = wᵀAw (exact at the optimum)
    iterations: int               # iterations performed
    converged: bool               # residual reached tol before max_iter
    residuals: list = field(default_factory=list)   # relative residual per iteration (index 0 = start)
    errors: list = field(default_factory=list)      # ‖w_k − w_ref‖ per iteration, if w_ref was given


def project_budget(v, budget=1.0, a=None):
    """Euclidean projection onto {w : aᵀw = b}; default a = 1, the budget hyperplane 1ᵀw = b."""
    if a is None:
        return v - (v.sum() - budget) / v.size
    return v - (a @ v - budget) / (a @ a) * a


def _project_gradient(g, a=None):
    # component of the gradient inside a⊥ (default 1⊥): zero exactly at the KKT point
    if a is None:
        return g - g.mean()
    return g - (a @ g) / (a @ a) * a


def _problem(Sigma, rho, precondition, w0):
    """Set up  min ½yᵀQy  s.t.  aᵀy = 1  and the map back to weights w = scale·y.

    Plain: Q = A, a = 1 (None), y = w. Preconditioned (#22): Q = PᵀAP, a = p, w = p·y.
    The start is the same portfolio in both cases (equal weights unless w0 is given).
    """
    A = regularize(Sigma, rho)
    n = A.shape[0]
    w = np.full(n, 1.0 / n) if w0 is None else project_budget(np.asarray(w0, float))
    if not precondition:
        return A, None, None, w
    Q, p = precondition_diagonal(A)
    return Q, p, p, w / p


def _descent(Q, a, scale, y, eta, beta, exact, tol, max_iter, w_ref, budget=1.0, blowup=1e8):
    """Core loop for  min ½yᵀQy  s.t.  aᵀy = b  (a = None means a = 1).

    - fixed step  : y ← P(y − η∇f(y))               (projected gradient)
    - exact step  : η_k = g_pᵀg_p / g_pᵀQg_p          (lecture 3 exact line search, g_p = projected gradient)
    - momentum β>0: y ← y − η g_p + β(y − y_prev)    (heavy ball)

    Steps along g_p and y − y_prev stay in a⊥, so the iterates stay feasible; the projection
    after every step only removes rounding drift. Stopping rule: ‖g_p‖ ≤ tol·‖g_p(y_0)‖.
    The run stops early (converged = False) if the residual grows above `blowup` (divergence).
    """
    to_w = (lambda v: v) if scale is None else (lambda v: scale * v)
    g = Q @ y
    gp = _project_gradient(g, a)
    r0 = np.linalg.norm(gp)
    residuals, errors = [1.0], []
    if w_ref is not None:
        errors.append(np.linalg.norm(to_w(y) - w_ref))

    y_prev = y
    converged = r0 == 0.0
    k = 0
    while not converged and k < max_iter:
        step = (gp @ gp) / (gp @ (Q @ gp)) if exact else eta
        if beta:
            y, y_prev = project_budget(y - step * gp + beta * (y - y_prev), budget, a), y
        elif exact:
            y = project_budget(y - step * gp, budget, a)
        else:
            y = project_budget(y - step * g, budget, a)
        g = Q @ y
        gp = _project_gradient(g, a)
        k += 1
        res = np.linalg.norm(gp) / r0
        residuals.append(res)
        if w_ref is not None:
            errors.append(np.linalg.norm(to_w(y) - w_ref))
        converged = res <= tol
        if not np.isfinite(res) or res > blowup:
            break
    # λ = wᵀAw = yᵀQy (Q = PᵀAP, w = Py)
    return IterResult(to_w(y), float(y @ g), k, converged, residuals, errors)


def projected_gradient(Sigma, rho=0.0, tol=1e-8, max_iter=200_000, step=None, w0=None, w_ref=None,
                       precondition=False):
    """Projected gradient descent:  w ← P(w − η ∇f(w)),  ∇f(w) = Aw,  η = 1/L,  L = λ_max(A).

    Start: equal weights (feasible). Stopping rule: the projected gradient
    ‖Aw − mean(Aw)·1‖, which is zero exactly at the KKT point, falls below
    tol times its starting value. It contracts at least by the factor
    q = 1 − μ/L per step, where μ is the smallest eigenvalue of A on 1⊥.

    step         : None → 1/L;  a number → that fixed step (e.g. 2/(μ+L));
                   "exact" → exact line search η_k = g_pᵀg_p / g_pᵀAg_p on the projected gradient (#20).
    precondition : run in y = w/p with Ã = PᵀAP, p = 1/√diag(A), constraint pᵀy = 1 (#22).
                   The residual is then measured in y; compare runs with the course rule (w_ref).
    """
    Q, a, scale, y = _problem(Sigma, rho, precondition, w0)
    exact = isinstance(step, str)
    if exact and step != "exact":
        raise ValueError(f"unknown step rule {step!r}")
    eta = 1.0 / np.linalg.eigvalsh(Q)[-1] if step is None else step
    return _descent(Q, a, scale, y, eta, 0.0, exact, tol, max_iter, w_ref)


def heavy_ball(Sigma, rho=0.0, tol=1e-8, max_iter=200_000, eta=None, beta=None, w0=None, w_ref=None,
               precondition=False):
    """Heavy-ball momentum with the budget projection (lecture 3, section 5; issue #21):

        w_{k+1} = w_k − η g_p(w_k) + β (w_k − w_{k−1}),   w_{−1} = w_0,

    with g_p the gradient Aw projected onto 1⊥. Default η, β are the tuned values
    (`heavy_ball_params`) for μ, L of A restricted to the constraint subspace, which give
    about √κ·ln(1/ε) iterations instead of κ·ln(1/ε). Not a descent method: the residual
    may go up in some steps. Same stopping rule and start as `projected_gradient`.
    """
    Q, a, scale, y = _problem(Sigma, rho, precondition, w0)
    if eta is None or beta is None:
        ev = restricted_eigenvalues(Q, a)
        eta_t, beta_t = heavy_ball_params(ev[0], ev[-1])
        eta = eta_t if eta is None else eta
        beta = beta_t if beta is None else beta
    return _descent(Q, a, scale, y, eta, beta, False, tol, max_iter, w_ref)


def conjugate_gradient(Sigma, rho=0.0, tol=1e-8, max_iter=10_000, w_ref=None):
    """Conjugate gradient on A x = 1 (A symmetric positive definite), then w = x / 1ᵀx.

    Since w* ∝ A⁻¹1, this solves the GMV problem. Stopping rule: ‖1 − Ax‖ / ‖1‖ ≤ tol.
    In exact arithmetic CG ends in at most n steps; the error bound shrinks like
    ((√κ − 1)/(√κ + 1))^k, so roughly √κ iterations are needed instead of κ.
    """
    A = regularize(Sigma, rho)
    n = A.shape[0]
    b = np.ones(n)
    x = np.zeros(n)
    r = b.copy()
    p = r.copy()
    rr = r @ r
    b_norm = np.sqrt(rr)
    residuals, errors = [1.0], []
    if w_ref is not None:
        errors.append(np.linalg.norm(np.full(n, 1.0 / n) - w_ref))   # x = 0 has no direction yet

    converged = False
    k = 0
    while not converged and k < max_iter:
        Ap = A @ p
        a = rr / (p @ Ap)
        x += a * p
        r -= a * Ap
        rr_new = r @ r
        p = r + (rr_new / rr) * p
        rr = rr_new
        k += 1
        residuals.append(np.sqrt(rr) / b_norm)
        if w_ref is not None:
            errors.append(np.linalg.norm(x / x.sum() - w_ref))
        converged = residuals[-1] <= tol

    lam = 1.0 / x.sum()
    return IterResult(lam * x, float(lam), k, converged, residuals, errors)


# ---------------------------------------------------------------- stopping rules

def steps_to_relative(errors, w_star, tol=1e-6):
    """Course stopping rule (lectures 4–5 `steps_to`): first k with ‖w_k − w*‖ < tol·‖w*‖.

    `errors` is the list ‖w_k − w*‖ that the iterative solvers record when called with
    w_ref = w*. Returns None if the tolerance is never reached.
    """
    reached = np.asarray(errors) < tol * np.linalg.norm(w_star)
    return int(np.argmax(reached)) if reached.any() else None
