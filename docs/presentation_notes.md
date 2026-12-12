# Presentation notes (≈ 5 minutes)

Material for the slide deck: one block per slide with a title, the figure to use (all in `figures/`), the key numbers, and a speaker script of about 35–40 seconds (≈ 90–100 words). Total ≈ 5 min.

All numbers come from `notebooks/00_main.ipynb` (and 01–05). The example window is T = 60 days ending 2026-10-30; the backtest test period is 2021-01 → 2026-11.

| # | Slide | Figure | Time |
|---|---|---|---|
| 1 | Problem: Σ̂ is noisy and ill-conditioned | `01_spectrum.png` (or `01_marchenko_pastur.png`) | 0:40 |
| 2 | Model: ridge GMV, KKT, multiplier | `02_multiplier_decomposition.png` | 0:45 |
| 3 | Methods: direct vs gradient solvers, convergence vs κ | `02_iterations_vs_kappa.png` | 0:45 |
| 4 | Sensitivity of the weights | `03_weight_sensitivity.png` | 0:35 |
| 5 | Out of sample: the in-sample trap | `04_in_sample_trap.png` + test table | 0:50 |
| 6 | Extension: long-only (barrier, KKT) | `05_long_only_oos.png` or `05_barrier_path.png` | 0:30 |
| 7 | Conclusions, limitations, course links | (text) | 0:35 |
| 8 | AI usage statement | (text) | 0:10 |

---

## 1. Problem: a short history gives a noisy, ill-conditioned Σ̂

**Figure:** `01_spectrum.png` (eigenvalues for T = 30, 60, 120 and the full sample). Alternative: `01_marchenko_pastur.png`.

**Key numbers**
- 45 US large caps, 10 sectors, daily returns 2015–2026 (2994 days).
- κ(Σ̂): T = 30 → ∞ (rank 29), T = 60 → ≈ 4000, T = 120 → ≈ 490, full sample → ≈ 200.
- Marchenko–Pastur: noise alone gives κ ≈ 194 at T = 60; observed median ≈ 1740.

**Script.** We want the minimum-variance portfolio of 45 stocks, and we only trust the last two to six months of data, so the covariance is estimated from 60 to 120 days, not many more than the number of assets. The plot shows what this does to the spectrum: with 30 days the matrix is singular, with 60 days the smallest eigenvalues fall two orders of magnitude below the full-sample ones. The condition number is about 4000. Random-matrix theory tells us most of this spread is pure noise, and unfortunately the minimum-variance portfolio puts its weight exactly in those smallest, noisiest directions.

## 2. Model: ridge-regularized GMV

**Figure:** `02_multiplier_decomposition.png` (λ* = variance + penalty against α).

**On the slide**
```
min ½ wᵀQw  s.t. 1ᵀw = 1,   Q = Σ̂ + ρI,   ρ = α·tr(Σ̂)/n
w* = Q⁻¹1 / 1ᵀQ⁻¹1,   λ* = 1 / 1ᵀQ⁻¹1 = w*ᵀQw*
κ(Q) = (λmax + ρ) / (λmin + ρ)
```

**Key numbers**
- ρ → 0: classic GMV; ρ → ∞: equal weights 1/n.
- On the example window, α = 0 → 0.1 → 10: the shorts go −0.89 → −0.32 → 0, and the in-sample vol goes 4.0% → 4.4% → 7.4%.

**Script.** Our model is the global minimum-variance portfolio with only the budget constraint, so shorting is allowed and expected returns are left out on purpose. Ridge adds ρ times the identity. That is the same as a penalty ρ/2 times the squared norm of w, so it punishes large long and short positions. It shifts every eigenvalue by ρ, so the condition number falls. The problem is convex, so the KKT conditions are a 46×46 linear system. The multiplier λ* is the optimal regularized variance and the shadow price of the budget. A finite difference reproduces it to 12 digits, and the figure splits it into true variance and penalty.

## 3. Methods: direct and gradient-based solvers

**Figure:** `02_iterations_vs_kappa.png` (iterations against κ: PGD, exact line search, heavy ball, CG).

**Key numbers** (to ε = 1e-8)

| α | κ(Q) | PGD | heavy ball | CG |
|---|---|---|---|---|
| 0 | 2775 | 30526 | 642 | 72 |
| 0.1 | 96 | 1192 | 111 | 37 |
| 1 | 10.8 | 149 | 34 | 17 |
| 10 | 2.0 | 23 | 12 | 8 |

- Cholesky / KKT: ≈ 30 µs; PGD at α = 0: ≈ 0.3 s.
- Exact line search: ≈ 2× fewer PGD steps, still ∝ κ. Diagonal preconditioning: ≤ 1.4×, because the noise is not a scaling problem.

**Script.** We solved the problem four ways. The direct solvers, Cholesky and the KKT system, are Newton's method, which is exact in one step on a quadratic; they don't care about κ. Projected gradient descent takes a 1/L step and projects back onto the budget hyperplane. Its iteration count grows linearly with κ: 30 thousand steps without regularization, 149 at α = 1. So ridge makes gradient descent 200 times faster. Momentum and conjugate gradient grow only like √κ, and all of them agree with the closed form. Preconditioning helped only 1.4×, because the ill-conditioning is estimation noise and not different scales.

## 4. Sensitivity: how much do the weights move?

**Figure:** `03_weight_sensitivity.png` (‖Δw‖ against α for the parametric bootstrap and the window shift).

**Key numbers**
- Parametric bootstrap (draw 60 days from N(0, Σ̂), re-estimate, re-solve), mean ‖Δw‖: 1.05 at α = 0, 0.17 at α = 0.1, 0.065 at α = 1.
- Shifting the window by one day: 0.87 at α = 0, 0.01 at α = 1.
- At α = 0: max |w| ≈ 0.55, sum of shorts ≈ −2.4.

**Script.** Next we perturbed the data. We drew new 60-day histories from the estimated covariance and solved again. Without regularization the weights move by more than the whole budget, and simply moving the window by a single day does almost the same. So these weights are noise, not information. With α = 0.1 the change is six times smaller, with α = 1 sixteen times. We could not use the ordinary day-resampling bootstrap: with 60 days it keeps only about 38 distinct days, so every resampled covariance is singular.

## 5. Out of sample: the in-sample trap

**Figure:** `04_in_sample_trap.png` (promised in-sample vol vs delivered out-of-sample vol against α).

**Test table** (2021-01 → 2026-11, T = 60, monthly rebalance; α chosen on 2015-07 → 2020-12)

| strategy | vol | return | Sharpe | max DD | turnover |
|---|---|---|---|---|---|
| ridge α* = 0.22 | **12.1%** | 6.7% | 0.60 | −18.7% | 1.34 |
| sample GMV (α = 0) | 22.5% | 2.8% | 0.24 | −35.6% | 7.35 |
| Ledoit–Wolf | 12.0% | 6.4% | 0.58 | −21.5% | 1.22 |
| long-only GMV | 12.0% | 8.6% | 0.75 | −18.8% | 0.91 |
| 1/n | 13.7% | 15.6% | 1.13 | −17.7% | 0.05 |

**Script.** Now the real test. Every month we estimate from the previous 60 days and hold the portfolio for the next month. The grey line is what each portfolio promises in-sample; the blue line is what it delivers. Without regularization it promises 4.6% volatility and delivers 22.5%, worse than equal weights. We picked α on 2015–2020 and evaluated once on 2021–2026. Ridge halves the risk to 12.1%, with five times less trading. Ledoit–Wolf and the long-only portfolio end at the same level. Equal weights had the best return in this period, but our claim is about risk.

## 6. Extension: the long-only portfolio

**Figure:** `05_long_only_oos.png` (or `05_barrier_path.png` for the method).

**Key numbers**
- Log barrier + Newton on the budget hyperplane: 90 Newton steps over 12 values of t, a few milliseconds.
- 21 of 45 stocks held; KKT check (lecture 6) passes to 1e-15 after polishing, and the result equals cvxpy.
- Bootstrap ‖Δw‖ 1.05 → 0.17, test vol 11.6% (T = 120) / 12.0% (T = 60).

**Script.** As an extension we added w ≥ 0. There is no closed form any more, so we used the log-barrier method from lecture 7 with Newton steps, and verified the result with the KKT procedure of lecture 6. The constraint itself acts as a regularizer: the weights become six times more stable, and out of sample it does as well as ridge.

## 7. Conclusions, limitations, course links

**On the slide**
- T ≈ n: Σ̂ is ill-conditioned by noise (κ ≈ 2800).
- Ridge fixes the algorithm (κ 2800 → 11, PGD 200× faster) and the statistics (weights 6–16× more stable, OOS vol halved).
- In-sample variance is the wrong guide.
- Some regularization matters more than which one (ridge ≈ LW ≈ long-only).
- **Limitations:** survivorship bias (today's large caps); one six-year test period; unadjusted spin-offs (PFE/Viatris, MRK/Organon); no expected returns.
- **Course links:** ridge = penalty (L7) and ridge regression with validated ρ (L4); direct solve = one Newton step (L2); κ = L/μ and the zig-zag, line search, heavy ball (L3); budget KKT and CG (L5); KKT check (L6); penalty and barrier (L7).

**Script.** To sum up: with as many days as assets, the covariance is ill-conditioned because of noise. Ridge regularization fixes both sides of the problem. On the optimization side, the condition number falls from 2800 to 11 and gradient descent becomes 200 times faster. On the statistical side, the weights become an order of magnitude more stable and the realized risk halves. The main limitations are survivorship bias and a single test period. Almost every lecture of the course appears somewhere in the project.

## 8. AI usage statement

- **Adam Kalmar:** Claude Code (Anthropic, model Claude Opus 5.5), used as a coding assistant for: planning and breaking the work into issues; implementing the `src/` modules (solvers, backtest, sensitivity, constrained methods) and the pytest suite; drafting the notebooks and the plotting code; cross-checking our code against the lecture notebooks; writing up results, the README and commit messages; reviewing code.
- **[Teammate name]:** [tools and what they were used for – to be filled in].
- All modelling decisions were made by the team. Every number is produced by code checked by 105 automated tests (including agreement with the lecture functions and with cvxpy) and re-run by us; the AI was not used as a source of results.

**Script.** We used Claude Code as a coding assistant, for implementation, tests and write-ups. The modelling decisions are ours, and every result is checked by tests against the lecture code.

---

## Likely questions

- **Why no expected returns?** Estimating μ from 60 days is far noisier than estimating Σ; the error in μ would swamp the effect we study. The GMV isolates the covariance problem.
- **Why is ρ relative (α · mean variance)?** Daily variances are about 1e-4, so an absolute ρ has no meaning. With Bitcoin we use the median variance, because BTC alone inflates the mean.
- **Why not a 70/15/15 split?** Only one parameter (α, plus T) is tuned; 15% blocks would hold only about 21 rebalances. Validation 2015-07 → 2020-12 and one test 2021 → 2026 keep enough rebalances in both.
- **Why a parametric bootstrap?** The iid bootstrap of days keeps about 38 distinct days out of 60, so the resampled Σ̂ has rank ≤ 37 < 45 and α = 0 is impossible.
- **Why ridge and not Ledoit–Wolf?** Out of sample they are equal (12.1% vs 12.0%). Ridge is the explicit optimization view: a penalty with a tunable ρ, the spectrum shift and the conditioning; Ledoit–Wolf chooses its shrinkage automatically.
- **Why does 1/n have the best return?** Minimum-variance portfolios underweight the volatile winners of 2021–2026 (such as NVDA and LLY), and the universe has survivorship bias. Our claim is about risk.
- **Why does CG need more than n = 45 iterations?** In exact arithmetic it would stop by n; rounding errors break conjugacy, so it levels off at about 70.
- **Why is the exact line search only 2× faster?** It still zig-zags; its rate is governed by κ just like the fixed 1/L step (lecture 3).
- **Isn't the bootstrap sensitivity circular?** It measures estimation noise for a fixed "true" Σ̂. The window shift uses real data and gives the same picture, and the synthetic oracle (notebook 03) with a known Σ confirms that regularization lowers the true variance.
