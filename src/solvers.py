"""Solvers and helpers for the ridge-regularized global minimum-variance (GMV) problem

    min_w  ½ wᵀ A w   s.t.  1ᵀw = b,     A = Σ̂ + ρI   (b = 1: fully invested budget)

A is the lectures' Q (f = ½xᵀQx + cᵀx with c = 0 here); L = λ_max, μ = λ_min, κ = L/μ.

Lagrangian:  L(w, λ) = ½ wᵀAw − λ(1ᵀw − b)  ->  Aw = λ1,  1ᵀw = b.
Sign convention: our λ is lecture 4's ν (L = f − ν·h). Lectures 5–6 write L = f + v·h,
so their multiplier is v = −λ*, and their shadow price df*/db = −v equals our λ*.

- gmv_weights        : closed form w* = A⁻¹1 / (1ᵀA⁻¹1) via Cholesky (direct)
- gmv_kkt            : the (n+1) x (n+1) KKT linear system (direct)
- projected_gradient : gradient step + projection onto the budget hyperplane (iterative, ~κ iterations)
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


def budget_subspace_basis(n):
    """Orthonormal basis Q (n x (n−1)) of the subspace 1⊥ = {d : 1ᵀd = 0}.

    Feasible directions of the budget constraint live here; projected gradient descent
    effectively runs on the reduced matrix QᵀAQ.
    """
    # Householder-style construction: the last n−1 columns of a QR of [1, I] span 1⊥
    q, _ = np.linalg.qr(np.column_stack([np.ones(n), np.eye(n)[:, : n - 1]]))
    return q[:, 1:]


def restricted_eigenvalues(A):
    """Eigenvalues (ascending) of A restricted to 1⊥, i.e. of QᵀAQ. They interlace those of A."""
    Q = budget_subspace_basis(A.shape[0])
    return np.linalg.eigvalsh(Q.T @ A @ Q)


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


def project_budget(v, budget=1.0):
    # Euclidean projection onto {w : 1ᵀw = b}
    return v - (v.sum() - budget) / v.size


def projected_gradient(Sigma, rho=0.0, tol=1e-8, max_iter=200_000, step=None, w0=None, w_ref=None):
    """Projected gradient descent:  w ← P(w − η ∇f(w)),  ∇f(w) = Aw,  η = 1/L,  L = λ_max(A).

    Start: equal weights (feasible). Stopping rule: the projected gradient
    ‖Aw − mean(Aw)·1‖, which is zero exactly at the KKT point, falls below
    tol times its starting value. It contracts at least by the factor
    q = 1 − μ/L per step, where μ is the smallest eigenvalue of A on 1⊥.
    """
    A = regularize(Sigma, rho)
    n = A.shape[0]
    eta = 1.0 / np.linalg.eigvalsh(A)[-1] if step is None else step
    w = np.full(n, 1.0 / n) if w0 is None else project_budget(np.asarray(w0, float))

    g = A @ w
    r0 = np.linalg.norm(g - g.mean())
    residuals, errors = [1.0], []
    if w_ref is not None:
        errors.append(np.linalg.norm(w - w_ref))

    converged = r0 == 0.0
    k = 0
    while not converged and k < max_iter:
        w = project_budget(w - eta * g)
        g = A @ w
        k += 1
        res = np.linalg.norm(g - g.mean()) / r0
        residuals.append(res)
        if w_ref is not None:
            errors.append(np.linalg.norm(w - w_ref))
        converged = res <= tol
    return IterResult(w, float(w @ g), k, converged, residuals, errors)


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
