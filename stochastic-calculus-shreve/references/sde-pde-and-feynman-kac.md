# SDEs, PDEs, and the Feynman-Kac connection

See `SKILL.md` for the shared notation block and tags. Everything below is `[book-only]` unless marked otherwise.

## When to use this file

Use this file when a pricing question is really "what PDE does this expectation satisfy, and why," or "how do I turn a Monte Carlo pricing problem into a PDE solve (or vice versa)." The affine-yield bond-price ODEs that come out of this machinery, applied specifically to short-rate models, are collected in `references/term-structure-models.md` instead, to keep them next to the rest of the term-structure material.

## Markov SDEs and the Euler-Maruyama scheme

A general Ito SDE defines a Markov process (Theorem 6.3.1/Corollary 6.3.2):

`dX(u) = beta(u,X(u)) du + gamma(u,X(u)) dW(u), X(t)=x;  X(T) = X(t) + int_t^T beta(u,X(u)) du + int_t^T gamma(u,X(u)) dW(u)`
`E[h(X(T)) | F(t)] = g(t,X(t)), where g(t,x) = E^{t,x} h(X(T))`

the conditional law of `X(T)` given the whole past up to `t` depends only on `X(t)`. This is what lets a pricing function be written `g(t,x)` or `f(t,x)` rather than as a function of the whole path, and it underlies every closed-form short-rate and stock-price model elsewhere in this skill. The Euler-Maruyama scheme,

`X(t+delta) = x + beta(t,x) delta + gamma(t,x) sqrt(delta) * eps_1, then X(t+2delta) = X(t+delta) + beta(t+delta,X(t+delta)) delta + gamma(t+delta,X(t+delta)) sqrt(delta) * eps_2, ... with eps_i iid standard normal`

is the standard way to simulate such an SDE numerically when no exact sampler is available (used for CIR's short rate, for instance, where an exact noncentral-chi-square sampler exists and is preferred when available -- see `references/term-structure-models.md`).

## Feynman-Kac: turning an expectation into a PDE

Undiscounted case (Theorem 6.4.1, with Lemma 6.4.2):

`g(t,x) = E^{t,x} h(X(T));  g_t(t,x) + beta(t,x) g_x(t,x) + (1/2) gamma^2(t,x) g_xx(t,x) = 0,  g(T,x) = h(x)`

Discounted case (Theorem 6.4.3), the version used for pricing:

`f(t,x) = E^{t,x}[ e^{-r(T-t)} h(X(T)) ];  f_t(t,x) + beta(t,x) f_x(t,x) + (1/2) gamma^2(t,x) f_xx(t,x) = r f(t,x),  f(T,x)=h(x).  Key auxiliary fact: f(t,X(t)) is NOT a martingale, but e^{-rt} f(t,X(t)) IS a martingale.`

`[script]` This is independently re-derived on the Vasicek process with `h(x)=x^2`: the closed-form solution (built from the Vasicek mean/variance formulas in `references/brownian-motion-and-ito-calculus.md`) is checked against its own PDE residual, its terminal condition, and a fine Monte Carlo simulation of the SDE.

Recovering the Black-Scholes-Merton PDE from Feynman-Kac (rather than from the hedging argument in `references/brownian-motion-and-ito-calculus.md`):

`Under P-tilde: dS(u) = r S(u) du + sigma S(u) dW-tilde(u);  v_t(t,x) + r x v_x(t,x) + (1/2) sigma^2 x^2 v_xx(t,x) = r v(t,x)`

is a direct substitution of `beta = rx`, `gamma = sigma x` into the discounted Feynman-Kac PDE above, with `h(x) = (x-K)^+`.

## Local volatility, the CEV model, and Dupire

Replacing the constant `sigma` with a function `sigma(t,x)` (local volatility) generalizes the Black-Scholes PDE without changing its structure:

`v_t(t,x) + r x v_x(t,x) + (1/2) sigma^2(t,x) x^2 v_xx(t,x) = r v(t,x);  CEV special case: dS(t) = r S(t) dt + sigma S(t)^delta dW-tilde(t), delta in (0,1), i.e. sigma(t,x)=sigma*x^delta`

Dupire's formula inverts this relationship, recovering the local-volatility function implied by a full surface of observed option prices `c(0,T,x,K)` rather than assuming a parametric form:

`sigma^2(T,K) = [ c_T(0,T,x,K) + rK c_K(0,T,x,K) ] / [ (1/2) K^2 c_KK(0,T,x,K) ]`

Neither the CEV special case nor Dupire's formula is independently checked by code in this pass.

## Bond-pricing and bond-option PDEs

A zero-coupon bond price for a Markov short-rate model satisfies the same structural PDE as Feynman-Kac above, with terminal condition `f(T,r)=1` (the bond pays its face value at maturity) and the short rate itself playing the role of the discount rate inside the PDE:

`B(t,T) = E-tilde[ e^{-int_t^T R(s) ds} | F(t) ], B(T,T)=1;  Y(t,T) = -(1/(T-t)) log B(t,T);  f_t(t,r) + beta(t,r) f_r(t,r) + (1/2) gamma^2(t,r) f_rr(t,r) = r f(t,r),  f(T,r)=1 for all r`

A European option on a zero-coupon bond shares this exact PDE (same `beta`, `gamma`, same discounting term) and differs only in its terminal condition, which is the option's payoff rather than `1`:

`c_t(t,r) + beta(t,r) c_r(t,r) + (1/2) gamma^2(t,r) c_rr(t,r) = r c(t,r),  with c(T_1,r) = (f(T_1,r) - K)^+` [compare: same left-hand side as the bond PDE for `f(t,r)`, whose own terminal condition is `f(T_2,r)=1`]

The explicit ODE systems this PDE reduces to for the Vasicek and CIR short-rate models are collected in `references/term-structure-models.md`, next to the rest of the affine-yield material.

## The Asian option's augmented-state PDE

A path-dependent payoff like an Asian option's average-price payoff cannot be priced by a PDE in `(t,S(t))` alone, because the payoff depends on the whole path, not just the current value. The book's fix is to augment the state with a running integral:

`dY(u)=S(u)du (Y(0)=0); V(T)=((1/T) Y(T) - K)^+; v(t,x,y) satisfies v_t + r x v_x + x v_y + (1/2) sigma^2 x^2 v_xx = r v(t,x,y), terminal v(T,x,y)=(y/T - K)^+;  hedge Delta(t) = v_x(t,S(t),Y(t))`

a two-dimensional (degenerate, since `Y` has no diffusion term of its own) PDE in `(t,x,y)`. The full closed-form/Vecer-style change-of-numeraire treatment of the Asian option is in `references/exotic-options.md`.

## Kolmogorov forward and backward equations

The Kolmogorov backward equation is the same PDE as the undiscounted Feynman-Kac equation above, restated for the transition density `p(t,T,x,y)`:

`-p_t(t,T,x,y) = beta(t,x) p_x(t,T,x,y) + (1/2) gamma^2(t,x) p_xx(t,T,x,y)`

The Kolmogorov forward equation (Fokker-Planck) instead evolves the same transition density forward in its own `(T,y)` arguments, for a fixed starting point `(t,x)`:

`d/dT p(t,T,x,y) = - d/dy [ beta(T,y) p(t,T,x,y) ] + (1/2) d^2/dy^2 [ gamma^2(T,y) p(t,T,x,y) ]`

Neither equation's general transition-density statement is independently checked by code in this pass. The CIR model's transition density requires a boundary condition to keep the short rate strictly positive rather than merely nonnegative:

`CIR never reaches zero if a >= sigma^2/2 (equivalently 2a/sigma^2 >= 1); if 0 < a < sigma^2/2, the process hits zero but each hit is instantaneously followed by a return to positive values`

which is directly relevant to the CIR bond-price verification in `references/term-structure-models.md` (the Feller-violated parameter set used there deliberately falls in the second regime).

## Heston's stochastic-volatility model

`dS(t)=rS(t)dt+sqrt(V(t))S(t)dW_1(t), dV(t)=(a-bV(t))dt+sigma*sqrt(V(t))dW_2(t), dW_1 dW_2=rho dt;  c_t + r s c_s + (a-bv) c_v + (1/2) s^2 v c_ss + rho sigma s v c_sv + (1/2) sigma^2 v c_vv = r c`

This model is named and its SDE system and PDE are recorded here as book content; neither is independently checked by code in this pass, and no closed form for European option prices under Heston is worked out in the pages this skill draws from.
