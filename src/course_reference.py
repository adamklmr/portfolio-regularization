"""Reference implementations copied verbatim from the course notebooks (../class/*.ipynb).

They are used only to cross-check our own solvers (issues #17, #19, #20, #21, #27), so the notebooks
and tests run without the lecture files. Conventions are the lectures', not ours:

- `cg` minimizes ½xᵀQx + cᵀx (so Qx = −c),
- `budget_portfolio` uses L = f + v·h, so its multiplier is v = −λ* in our convention,
- `heavy_ball` minimizes ½xᵀQx (minimum at 0); `tuned` assumes μ = 1, L = κ.
"""
import numpy as np


def grad(f, x, h=1e-5):
    '''Numeric gradient of f at x (central differences).'''
    # Lecture 1 (01.ipynb, section 1: numerical differentiation)
    x = np.asarray(x, dtype=float)
    g = np.zeros_like(x)
    for i in range(len(x)):
        dx = np.zeros_like(x); dx[i] = h
        g[i] = (f(x+dx) - f(x-dx)) / (2*h)
    return g


def gradient_descent(Q, c, x0, step=None, n_steps=1000):         # f = 1/2 x'Qx + c'x;  step=None: exact line search
    # Lectures 4 and 5 (04.ipynb, 05.ipynb)
    x = np.array(x0, dtype=float)
    path = [x.copy()]
    for _ in range(n_steps):
        g = Q@x + c                                              # gradient
        if np.linalg.norm(g) < 1e-9: break
        alpha = step if step is not None else (g@g) / (g@Q@g)   # exact line search on a quadratic
        x = x - alpha*g
        path.append(x.copy())
    return np.array(path)


def cg(Q, c, x0, n_steps=1000, tol=1e-9, return_directions=False):                       # conjugate gradient: minimizes 1/2 x'Qx + c'x, returns the path
    # Lecture 5 (05.ipynb, section 1: conjugate gradient method)
    x = np.array(x0, dtype=float)
    r = -c - Q@x                                                # residual = -gradient
    p = r.copy()                                                # search direction
    path = [x.copy()]
    directions = [r.copy()]
    for _ in range(n_steps):
        if np.linalg.norm(r) < tol: break
        Qp = Q@p
        alpha = (r@r) / (p@Qp)
        x = x + alpha*p
        r_new = r - alpha*Qp
        p = r_new + (r_new@r_new)/(r@r)*p
        r = r_new
        path.append(x.copy())
        if return_directions:
          directions.append(p.copy())

    if return_directions:
      return np.array(path), np.array(directions)
    else:
      return np.array(path)


def budget_portfolio(Sigma, mu, gamma, b=1.):                   # solves the linear system for (w, v); budget sum(w) = b
    # Lecture 5 (05.ipynb, section 2: portfolio with budget)
    n = len(mu)
    K = np.block([[Sigma, np.ones((n, 1))], [np.ones((1, n)), np.zeros((1, 1))]])
    solution = np.linalg.solve(K, np.r_[gamma*mu, b])
    return solution[:n], solution[n]


def steps_to(path, x_star, tol=1e-6):                            # steps until |x - x*| < tol |x*|  (None = never)
    # Lectures 4 and 5 (04.ipynb, 05.ipynb)
    reached = np.linalg.norm(path - x_star, axis=1) < tol*np.linalg.norm(x_star)
    return int(np.argmax(reached)) if reached.any() else None


def heavy_ball(Q, x0, eta, beta, n_steps):                  # beta = 0: plain gradient descent
    # Lecture 3 (03.ipynb, section 5: momentum)
    x, x_prev = np.array(x0, float), np.array(x0, float)    # x_{-1} = x_0, i.e. v_0 = 0
    path = [x.copy()]
    for _ in range(n_steps):
        x, x_prev = x - eta*(Q@x) + beta*(x - x_prev), x
        path.append(x.copy())
    return np.array(path)


def tuned(kappa):                                           # mu = 1, L = kappa: best gradient step, ideal heavy-ball step and inertia
    # Lecture 3 (03.ipynb, section 5: the speed-up and the choice of eta, beta)
    mu, L = 1., float(kappa)
    return 2/(mu + L), 4/(np.sqrt(L) + np.sqrt(mu))**2, ((np.sqrt(kappa) - 1)/(np.sqrt(kappa) + 1))**2
