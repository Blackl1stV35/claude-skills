# Brownian motion and Ito calculus

See `SKILL.md` for the shared notation block and tags. Everything below is `[book-only]` unless marked otherwise.

## When to use this file

Use this file for questions about the primitive objects every pricing formula elsewhere in this skill is built from: what Brownian motion actually is, why its quadratic variation is deterministic, how the Ito integral is defined and why it needs the integrand to be adapted, and the mechanics of the Ito-Doeblin formula (the stochastic-calculus chain rule). If the question is really "does this specific option's closed form hold," go to `references/risk-neutral-pricing-and-completeness.md` or `references/exotic-options.md` instead; this file is about the machinery underneath those.

## Brownian motion and its quadratic variation

Brownian motion `W(t)` is built as the limit of a scaled symmetric random walk; the Central Limit Theorem gives `W(t) ~ Normal(0,t)`, and the construction extends to a process with independent, stationary, normally distributed increments, continuous paths, `W(0)=0`. Brownian motion is itself a martingale relative to its own filtration.

The single most load-bearing fact in the whole theory, used everywhere Ito calculus appears later in this skill: quadratic variation is deterministic, not random.

`[W,W](T) = lim_{||Pi||->0} sum_{j} (W(t_{j+1})-W(t_j))^2 = T  (almost surely)`  (Theorem 3.4.3)

This is proved by showing the sum of squared increments over a partition converges in mean square to `T` regardless of the realized path, and it is what makes the first entry of the Ito multiplication table used throughout this skill correct: `dW(t) dW(t) = dt, dt dW(t) = 0, dt dt = 0`.

`[build-check]` All closed forms and limit statements in this section (the scaled-random-walk CLT, the log-normal limit of the binomial model, the martingale and Markov properties, the exponential martingale, the Laplace transform of a first-passage time, the reflection principle, and the joint law of Brownian motion with its running maximum) were independently checked by Monte Carlo or against known asymptotic limits. A small, expected discrete-monitoring bias of about `+0.5826*sqrt(dt)` (the Broadie-Glasserman-Kou correction, reused later for the barrier-option closed form in `references/exotic-options.md`) showed up in checks of any claim that monitors a running extreme at discrete time steps; it is a discretization artifact of the check itself, not evidence against the continuous-time theorem.

A key consequence used repeatedly later: the exponential martingale

`Z(t) = exp{ sigma*W(t) - (1/2) sigma^2 t },   E[Z(t) | F(s)] = Z(s)`

is a genuine martingale for any constant `sigma`, which is the building block for both the stock-price solution of a geometric Brownian motion and for every Radon-Nikodym density process built later via Girsanov's theorem.

## The Ito integral

The Ito integral `integral_0^T Delta(t) dW(t)` is built first for simple (piecewise-constant, adapted) integrands by summing `Delta(t_i)[W(t_{i+1})-W(t_i)]`, then extended to general adapted, square-integrable integrands by an approximation argument. Two properties anchor everything built on top of it:

- The Ito integral is itself a martingale.
- Ito isometry: `E[I(t)^2] = E[ integral_0^t Delta(u)^2 du ]`, which is what makes variance computations for option-pricing formulas tractable.

A worked example the book uses to motivate why this is a genuinely new kind of integral (not an ordinary Riemann-Stieltjes integral applied pathwise):

`integral_0^t W(u) dW(u) = (1/2) W(t)^2 - (1/2) t  [Ito];  integral_0^T W(t) o dW(t) = (1/2) W(T)^2  [Stratonovich]`

not `(1/2)W(t)^2` as ordinary calculus would suggest for the Ito integral; the `-(1/2)t` correction term is exactly the quadratic-variation contribution, and it is the reason the Stratonovich integral (which does recover the ordinary-calculus answer but loses the martingale property) is not used for pricing theory.

For a deterministic integrand `Delta(s)` (not itself random), the Ito integral is normally distributed:

`I(t) = integral_0^t Delta(s) dW(s) with Delta nonrandom; I(t) ~ Normal(0, integral_0^t Delta(s)^2 ds); E exp(u I(t)) = exp((1/2) u^2 integral_0^t Delta(s)^2 ds)`

This single fact is what makes many of the explicit Gaussian-model computations later in this skill (Vasicek short rate, Gaussian forward-rate models) tractable in closed form.

## The Ito-Doeblin formula

For a twice-differentiable `f` and Brownian motion `W(t)`:

`df(W(t)) = f'(W(t)) dW(t) + (1/2) f''(W(t)) dt`

and for a general Ito process `X(t) = X(0) + integral_0^t Delta(u) dW(u) + integral_0^t Theta(u) du` (with `[X,X](t) = integral_0^t Delta(u)^2 du`, `dX dX = Delta(t)^2 dt`):

`df(t,X(t)) = f_t dt + f_x dX(t) + (1/2) f_xx d[X,X](t) = [f_t + f_x Theta + (1/2) f_xx Delta^2] dt + f_x Delta dW(t)`

where `d[X,X](t)` is computed with the multiplication table above. This is the chain rule that replaces ordinary calculus's chain rule whenever a function of a stochastic process needs to be differentiated; essentially every derivation elsewhere in this skill (the Black-Scholes-Merton PDE, Feynman-Kac, every closed-form bond price) is an application of this formula followed by matching terms to make a drift vanish or satisfy a PDE.

## Stochastic differential equations built from the Ito integral

A generalized geometric Brownian motion has the explicit solution

`X(t) = integral_0^t sigma(s) dW(s) + integral_0^t (alpha(s) - (1/2) sigma(s)^2) ds; S(t) = S(0) exp(X(t)); dS(t) = alpha(t) S(t) dt + sigma(t) S(t) dW(t)`

recovered by applying the Ito-Doeblin formula to `log S(t)`. This is the template stock-price model used in `references/risk-neutral-pricing-and-completeness.md`.

The Vasicek short-rate model is a linear (affine) SDE with an explicit Gaussian solution:

`dR(t) = (alpha - beta R(t)) dt + sigma dW(t); R(t) = exp(-beta t) R(0) + (alpha/beta)(1-exp(-beta t)) + sigma exp(-beta t) integral_0^t exp(beta s) dW(s); E R(t) = exp(-beta t) R(0) + (alpha/beta)(1-exp(-beta t)); Var R(t) = (sigma^2/(2 beta)) (1 - exp(-2 beta t))`

(mean reverting to `alpha/beta` at rate `beta`); this mean and variance are the building block for the Vasicek bond-pricing closed form in `references/term-structure-models.md`. The CIR short-rate model,

`dR(t) = (alpha - beta R(t)) dt + sigma sqrt(R(t)) dW(t); E R(t) = exp(-beta t) R(0) + (alpha/beta)(1-exp(-beta t)); Var R(t) = (sigma^2/beta) R(0) (exp(-beta t) - exp(-2 beta t)) + (alpha sigma^2/(2 beta^2)) (1 - 2 exp(-beta t) + exp(-2 beta t))`

has no closed-form path (the square-root diffusion coefficient blocks the same trick used for Vasicek), but its mean and variance can still be computed in closed form; as `t` grows, `Var R(t)` tends to `alpha sigma^2/(2 beta^2)`.

## Black-Scholes-Merton: the real-world hedging derivation

Before risk-neutral pricing is introduced (see `references/risk-neutral-pricing-and-completeness.md`), the book first derives the Black-Scholes-Merton PDE directly from a self-financing hedging argument: build a portfolio of `Delta(t)` shares and the rest in a money-market account, set its value equal to the option's value at every instant, and use the Ito-Doeblin formula on both the option's value process and the hedging portfolio's value process to force a PDE plus a delta-hedging rule,

`Delta(t) = c_x(t, S(t))`

where `c(t,x)` solves the PDE

`c_t(t,x) + r x c_x(t,x) + (1/2) sigma^2 x^2 c_xx(t,x) = r c(t,x), for 0<=t<T, x>=0; terminal condition c(T,x) = (x-K)^+; boundary conditions c(t,0) = 0 and lim as x to infinity of [c(t,x) - (x - exp(-r(T-t)) K)] = 0`

`[script]` The resulting closed-form call price and its delta, gamma, and theta (calendar-time convention) are independently re-derived by `scripts/verify_closed_forms.py` (see `references/risk-neutral-pricing-and-completeness.md` for the full closed form and Greeks). Vega has no closed form displayed in the book on the pages this skill draws from; the script includes it as an ordinary Black-Scholes vega formula, not as a numbered Shreve equation.

Put-call parity,

`f(t,x) = x - exp(-r(T-t)) K; For(t) = exp(r(T-t)) S(t); put-call parity: f(t,x) = c(t,x) - p(t,x)` (requires only a constant interest rate and a liquid, frictionless stock market, no distributional assumption on the stock); `under Black-Scholes-Merton: p(t,x) = K exp(-r(T-t)) N(-d_minus(T-t,x)) - x N(-d_plus(T-t,x))`

follows directly from the linearity of the PDE and matching terminal conditions, and the general identity `f(t,x) = c(t,x) - p(t,x)` holds independently of whichever specific pricing model is used for `c` and `p`, as long as both are European and share strike and maturity; only the Black-Scholes-Merton put formula itself additionally assumes constant volatility and geometric Brownian motion.

## Multidimensional Brownian motion and correlated processes

For two independent Brownian motions, the two-dimensional Ito-Doeblin formula and the Ito product rule extend the single-variable machinery directly:

`dWi(t) dWj(t) = 0 for independent Wi, Wj (i not equal j); for X, Y Ito processes with diffusion coefficients sigma_11, sigma_12 (for X) and sigma_21, sigma_22 (for Y) against a 2-d Brownian motion: df(t,X,Y) = f_t dt + f_x dX + f_y dY + (1/2) f_xx dX dX + f_xy dX dY + (1/2) f_yy dY dY; Ito product rule: d(X(t)Y(t)) = X(t) dY(t) + Y(t) dX(t) + dX(t) dY(t)` Correlated geometric Brownian motions (used for basket and exchange options elsewhere in derivatives theory, though not worked out in detail in this skill) are built by taking linear combinations (a rotation) of independent Brownian motions to produce a target correlation.

Levy's characterization theorem states the converse direction: any continuous martingale with quadratic variation equal to `t` is itself a standard Brownian motion. This is the tool used later (in `references/risk-neutral-pricing-and-completeness.md`) to confirm that a drift-adjusted process really is a Brownian motion under a new measure, without having to re-derive its distribution from scratch.

The Brownian bridge (a Brownian motion conditioned to hit a specific value at a specific future time) has an explicit covariance structure and an explicit joint density with its own maximum; it is used in `references/american-options.md` to build an independent Monte Carlo check of the perpetual American put formula. The Brownian-bridge joint-density derivation is one of the more intricate multi-page derivations in the book and is flagged as the part of this material transcribed with the least independent re-derivation.
