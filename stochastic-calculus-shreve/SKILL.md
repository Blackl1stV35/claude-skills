---
name: stochastic-calculus-shreve
description: Use this skill for derivatives-pricing theory questions grounded in continuous-time stochastic calculus -- risk-neutral pricing, Ito calculus, the Black-Scholes-Merton PDE and formula, Girsanov's theorem, Feynman-Kac, exotic option payoffs (barrier, lookback, Asian), American option free-boundary problems, change of numeraire, affine term-structure and HJM models, and jump-diffusion pricing. Triggers on questions about why a pricing formula holds, what conditions a closed form needs, how to price or hedge a derivative under a given model, or whether a proposed formula is dimensionally/measure-theoretically consistent. Distilled from Steven Shreve, "Stochastic Calculus for Finance II: Continuous-Time Models" (Springer), in the skill's own words, with a companion script that independently re-derives 36 of the core numerical claims.
---

# Stochastic calculus for derivatives pricing (Shreve)

This skill is a decision aid for continuous-time derivatives-pricing theory. It does not predict markets and is not investment advice; it answers "does this pricing argument hold together, and under what conditions" questions by pointing at the right closed form, the conditions that closed form needs, and how confident to be in it.

Work top-down:

1. Identify the question's topic (pricing measure, a specific closed form, a model family, a hedge) and open the matching file under `references/`.
2. Before using any formula, check its confidence tag in that file's own text and in the "Source and limits" section below: `[script]`, `[build-check]`, or `[book-only]`. A `[book-only]` formula should be treated as "correctly transcribed from the book," not as "independently tested."
3. For the seven areas tagged `[script]`, `scripts/verify_closed_forms.py` is a runnable, reproducible check. Read its header before trusting a number from it; it states its own tolerance policy and seeds.
4. Every formula in `references/` is quoted in the book's own plain-text notation (the way the source chapter wrote it), not retyped into a house style. Use the notation block immediately below as a translation key when two chapters use the same letter for different things, or different letters/fonts for the same thing.

## Shared notation

The book is not fully notationally uniform across chapters (see the per-chapter collision notes in `references/term-structure-models.md` and elsewhere); this block gives the default meaning of each symbol and flags the known exceptions. Formulas elsewhere in this skill are quoted as the source chapter wrote them -- some use `W(t)`-style parenthesized time arguments with plain-text Greek-letter names (`sigma`, `theta`, `lambda`), others use Unicode Greek letters directly; both spellings appear verbatim where the source used them.

| Symbol | Default meaning |
|---|---|
| `Omega, F, P` | Sample space, sigma-algebra, real-world probability measure |
| `F(t)` | Filtration (information available at time t) |
| `W(t)` | Standard Brownian motion under P (or under whichever measure is named in context) |
| `P-tilde` (written `P~` or `P̃`), `W-tilde` | Risk-neutral measure and the Brownian motion that is standard under it, via Girsanov's theorem |
| `Z(t)` | Radon-Nikodym derivative process, `dP-tilde/dP` restricted to `F(t)` |
| `theta` | Market price of risk, `theta = (mu - r)/sigma` for a single stock/single Brownian motion |
| `r` | Risk-free interest rate (constant unless a model section says otherwise) |
| `mu, sigma` | Real-world drift and volatility of a stock's return |
| `S(t)` or `X(t)` | Risky asset (stock) price process |
| `D(t) = exp(-integral of r)` | Discount process |
| `K, T` | Strike and expiration/maturity |
| `c(t,x)` | Price of a call as a function of calendar time and current stock price; `c_t, c_x, c_{xx}` are its partial derivatives (the book's "theta/delta/gamma" convention uses calendar time t, not time-to-maturity tau) |
| `tau = T - t` | Time to maturity |
| `N(.)`, `n(.)` | Standard normal CDF and PDF |
| `R(t)` or `r(t)` | Short rate in a term-structure model (overloaded with the constant rate `r` -- context disambiguates) |
| `B(t,T)` | Zero-coupon bond price at time t maturing at T |
| `f(t,T)` | Instantaneous forward rate observed at t for date T |
| `L(t,T)` | Forward LIBOR rate (unrelated to "the long rate" `L(t)` of the two-factor short-rate models -- both appear in Chapter 10, see the collision list in `references/term-structure-models.md`) |
| `N(t)` (no parentheses issue) | Also used, unrelated to the normal CDF, as a Poisson counting process in jump-process material -- context disambiguates |
| `M(t)` | Compensated Poisson process, `N(t) - lambda t` |
| `[X,X](t)` | Quadratic variation of X on `[0,t]` |

## Need / file

| Need | File |
|---|---|
| Probability-space foundations, sigma-algebras, conditional expectation, martingales, filtrations | `references/probability-and-martingales.md` |
| Brownian motion properties, quadratic variation, Ito integral construction, Ito-Doeblin formula, multidimensional Ito calculus | `references/brownian-motion-and-ito-calculus.md` |
| Black-Scholes-Merton PDE/formula/Greeks, Girsanov's theorem, risk-neutral pricing, Martingale Representation Theorem, the two Fundamental Theorems of Asset Pricing, dividends, forwards/futures | `references/risk-neutral-pricing-and-completeness.md` |
| Feynman-Kac, SDE-to-PDE connections, local volatility/CEV, Kolmogorov forward/backward equations, Heston, Dupire | `references/sde-pde-and-feynman-kac.md` |
| Barrier options, lookback options, Asian options, delta-hedging breakdown near a barrier | `references/exotic-options.md` |
| American options, optimal stopping, free boundaries, smooth pasting, linear complementarity | `references/american-options.md` |
| Change of numeraire, forward measures, FX/Garman-Kohlhagen, random-interest-rate BSM | `references/numeraire-and-fx.md` |
| Affine-yield short-rate models (Vasicek, CIR, two-factor), HJM, forward-LIBOR/Black caplet | `references/term-structure-models.md` |
| Poisson/compound-Poisson processes, jump-diffusion pricing and hedging, market completeness with jumps | `references/jump-processes.md` |

## Running the verification script

`scripts/verify_closed_forms.py` needs `numpy` and `scipy`. It runs in about five minutes and prints an explicit PASS/FAIL line for each of its 36 sub-checks plus three negative controls (checks that are expected to fail, included to prove the test methodology has power). Run it with a plain `python scripts/verify_closed_forms.py`; it uses fixed seeds, so a clean run should reproduce the same PASS/FAIL pattern every time. A FAIL on a non-negative-control check means something in the surrounding reference material should be re-examined before being trusted, not silently worked around.

## Source and limits

This skill paraphrases Shreve's book; it does not reproduce the book's own sentences, and book page numbers are given only where a specific location matters, using the book's printed page numbers (never an internal tooling offset). Three confidence tiers are used throughout `references/`, tagged inline as `[script]`, `[build-check]`, or `[book-only]`. The tier is assigned per formula, not per chapter, because several chapters mix tiers.

**`[script]` -- independently re-derived by `scripts/verify_closed_forms.py`, runnable and reproducible (36 sub-checks across 7 sections, 3 of them negative controls, full run about 5 minutes):**
- Black-Scholes-Merton call price and delta, gamma, theta (calendar-time convention) -- checked against finite differences and two independent Monte Carlo estimators (pathwise, and bump-and-revalue with common random numbers). Vega and rho are checked too, but as ordinary Black-Scholes formulas, not as numbered equations the book displays -- the book states vega exists without printing a closed form and does not cover rho on the pages read.
- Girsanov's theorem: the same European call priced three ways -- real-world simulation reweighted by the Radon-Nikodym derivative, direct risk-neutral simulation, and the closed form -- all agree; an unweighted real-world price is included as a negative control and correctly disagrees by a large margin.
- Feynman-Kac applied to the Vasicek short-rate process with a quadratic terminal payoff: closed form checked against its own PDE residual, its terminal condition, and a fine Euler-Maruyama Monte Carlo simulation.
- Vasicek zero-coupon bond price: exact-step short-rate sampler checked against closed-form mean/variance, then the bond price checked by Monte Carlo integration of the simulated short-rate path.
- CIR zero-coupon bond price: checked under both a Feller-condition-satisfied and a Feller-condition-violated parameter set, using an exact noncentral-chi-square short-rate sampler; nonnegativity of the short rate is confirmed to hold exactly, in contrast to a full-truncation Euler scheme shown alongside it for comparison (reported, not gating).
- The HJM no-arbitrage drift condition, in the one-factor case that reduces to Vasicek/Hull-White: confirmed algebraically against the chapter's own closed-form reduction, and confirmed to produce a martingale discounted bond price by simulation; a zero-drift negative control correctly fails.
- An up-and-out barrier call with discrete monitoring and the Broadie-Glasserman-Kou continuity correction: the corrected closed form matches a discrete-monitoring Monte Carlo simulation; the uncorrected closed form is included as a negative control and correctly fails.

**`[build-check]` -- verified once, during the writing of the underlying chapter notes, with an ad hoc check rather than a reusable script (results are reported as a conclusion, without the original verification session replayed):**
- Chapter 2 material: the tower property on a finite binomial tree, conditional Jensen's inequality, and the mean/variance of a jointly normal conditional distribution.
- Chapter 3 material: essentially every stated closed form and limit theorem for Brownian motion (quadratic variation, exponential martingale, first-passage Laplace transform, reflection principle, joint law of BM and its running maximum) against Monte Carlo or symbolic computation.
- Chapter 6 material beyond what the script covers: the Vasicek and CIR bond-pricing ODEs' closed forms against finite-difference PDE residuals.
- Chapter 7 material: the joint law of a drifted Brownian motion's running maximum and terminal value (quadrature check), the up-and-out barrier PDE/closed form (the same closed form the script also exercises, independently re-confirmed here via finite differences), and the Asian option's replicating-portfolio/change-of-numeraire construction (independent Euler integration plus dual Monte Carlo under two measures). The floating-strike lookback closed form itself was read and cross-checked against the underlying PDE in the writing pass but was not separately re-verified by code the way the barrier and Asian formulas were.
- Chapter 8 material: the perpetual American put closed form (checked against a corrected Monte Carlo simulation and a binomial lattice solver), the optimality of its exercise boundary, and the no-dividend American-equals-European-call identity.
- Chapter 9 material: the Garman-Kohlhagen FX option formula as an exact reparametrization of Black-Scholes, checked bit-for-bit across several parameter sets and against Monte Carlo; the forward-measure valuation shortcut under a stochastic, correlated short rate (with a negative control that correctly fails); and Theorem 9.4.2's collapse to ordinary Black-Scholes under a constant rate.
- Chapter 10 material: the two-factor Vasicek ODE system's closed-form solution, checked against a numerical ODE solver to high precision; and the Black caplet formula, checked against a large Monte Carlo simulation under the forward measure.
- Chapter 11 material: the compound Poisson process's moment generating function, and the compensated-Poisson martingale property, both checked by simulation; and the single-Poisson-driven call's differential-difference pricing equation, checked by finite-difference PDE residuals.

**`[book-only]` -- read from the book and transcribed carefully, with no independent numerical or symbolic check:**
- All of Chapter 1 (general probability theory) and the appendices (advanced probability background, the existence proof for conditional expectation, and the linear-algebra lemma completing the Second Fundamental Theorem's proof), except for a handful of small illustrative computations (summing a geometric-tail ternary expansion, enumerating Cantor-set stage probabilities, a least-squares solve of a transposed linear system) that are better described as informal spot checks than as a persisted verification pass.
- Within Chapter 5: multidimensional Girsanov and the Martingale Representation Theorem for more than one Brownian motion; the precise statement of when "no solution to the market-price-of-risk equations" implies an arbitrage (proved in the book for one explicit example, not in general); dividend-adjusted Black-Scholes (continuous-yield and lump-sum); and the forward-futures price spread under a stochastic, correlated short rate.
- Within Chapter 6: the Kolmogorov forward and backward equations for a general transition density, the CEV local-volatility special case, and the Heston stochastic-volatility PDE system.
- Within Chapter 7: the floating-strike lookback option's closed-form price (the PDE it solves was checked, see above, but the closed form's dimension-reduction algebra was not independently re-derived by code).
- Within Chapter 9: results the chapter cites from elsewhere without rereading them in this pass (Levy's characterization of Brownian motion, the Second Fundamental Theorem).
- Within Chapter 10: the two-factor CIR and two-factor mixed models (no closed form exists for either; the mixed model's PDE-to-ODE reduction is left by the book as an exercise and is not reproduced here), and the forward-LIBOR term-structure construction beyond the single caplet formula that was checked (the bond-volatility recursion and the multi-measure curve-building argument).
- Within Chapter 11: the market-price-of-risk equations for more than one possible jump size (incompleteness is shown by direct linear algebra on the governing equation, which is a deterministic check, not an empirical one) and the sign-pattern argument for delta-hedging error under jump risk (argued from convexity, not separately simulated beyond the cited illustrative runs).

A few book-stated results are flagged in the relevant `references/` file as asserted rather than proved on the pages this skill draws from (for example, the general claim that "no solution" to the market-price-of-risk equations implies an arbitrage, and the necessity direction of the HJM no-arbitrage condition); these are marked explicitly where they appear rather than silently upgraded to "proved."

This skill paraphrases; where a chapter's own working notes already offered a paraphrase of the book, this skill's wording is an independent second paraphrase, not a copy of the first one. Numbered-equation references (e.g. "eq. 5.2.3") point back to the book's own numbering for readers checking the source, not to any intermediate document.
