# Term-structure models: affine-yield, HJM, and forward LIBOR

See `SKILL.md` for the shared notation block and tags. Everything below is `[book-only]` unless marked otherwise.

## When to use this file

Use this file for fixed-income modelling: short-rate models with closed-form or ODE-based bond prices (Vasicek, CIR, and their two-factor extensions), the Heath-Jarrow-Morton forward-curve framework and its no-arbitrage drift condition, and the forward-LIBOR ("market model") approach built around the Black caplet formula.

## Notation collisions specific to this chapter

Reuse of symbols across the three model families in this chapter is a realistic source of bugs if code copies a symbol name without checking which sub-model it came from:

- `L` is overloaded: `L(t)` (the "long rate," a fixed relative-maturity yield) is unrelated to `L(t,T)` (forward LIBOR).
- `C1, C2, A` are reused as bond-price exponent functions in each of the Vasicek, CIR, and mixed affine-yield sub-models; they are model-specific, not interchangeable across sub-models.
- `sigma` is heavily overloaded: constant Vasicek/CIR diffusion coefficients, the HJM forward-rate diffusion function `sigma(t,T)`, and the PCA/historical-calibration aggregate volatility are all called `sigma` in different subsections. The one-factor Vasicek model's mean-reversion and diffusion constants are also spelled `alpha, beta, sigma` in chapter 4's SDE presentation but `a, b, sigma` in this chapter's bond-pricing ODEs and in `scripts/verify_closed_forms.py` -- the same model, two letter conventions, depending which chapter it is quoted from.
- `delta` is overloaded: the affine-yield models' interest-rate coefficients, the LIBOR tenor length, and a generic "small time step" all use `delta`.
- `K` inside the Black caplet material is overloaded: the cap's own `K` is a cash amount, while the caplet theorem's `K` is a rate (the cash amount divided by `tenor * notional`) -- a realistic source of an off-by-a-scaling-factor pricing bug if copied without converting.

## Affine-yield short-rate models

**Two-factor Vasicek**: sums two correlated Vasicek-type factors, reduced to a canonical (independent-factor) form via a Jordan-form change of variables (Lemma 10.2.1):

`General: dX1=(a1-b11 X1-b12 X2)dt+sigma1 dB1~, dX2=(a2-b21 X1-b22 X2)dt+sigma2 dB2~, R=eps0+eps1 X1+eps2 X2, dB1~dB2~=nu dt. Canonical: dY1=-lambda1 Y1 dt+dW1~, dY2=-lambda21 Y1 dt-lambda2 Y2 dt+dW2~, R=delta0+delta1 Y1+delta2 Y2, W1~ indep. W2~.`

The bond-price exponents solve an ODE system with separate closed forms for the `lambda1 != lambda2` and `lambda1 = lambda2` cases:

`B(t,T)=exp(-Y1 C1(tau)-Y2 C2(tau)-A(tau)), tau=T-t. C1'=-lambda1 C1-lambda21 C2+delta1; C2'=-lambda2 C2+delta2; A'=-(1/2)C1^2-(1/2)C2^2+delta0; all zero at tau=0. If lambda1!=lambda2: C2(tau)=(delta2/lambda2)(1-e^{-lambda2 tau}); C1(tau)=(1/lambda1)(delta1-lambda21 delta2/lambda2)(1-e^{-lambda1 tau})+(lambda21 delta2)/(lambda2(lambda1-lambda2))(e^{-lambda2 tau}-e^{-lambda1 tau}). If lambda1=lambda2: C1(tau)=(1/lambda1)(delta1-lambda21 delta2/lambda1)(1-e^{-lambda1 tau})+(lambda21 delta2/lambda1) tau e^{-lambda1 tau}.`

with the underlying Gaussian (Ornstein-Uhlenbeck) process solved explicitly via a matrix exponential:

`dY=-Lambda Y dt+dW~, Lambda=[[lambda1,0],[lambda21,lambda2]]; Y(t)=e^{-Lambda t}Y(0)+int_0^t e^{-Lambda(t-u)}dW~(u); e^{Lambda t} has diagonal e^{lambda1 t}, e^{lambda2 t} with off-diagonal (lambda21/(lambda1-lambda2))(e^{lambda1 t}-e^{lambda2 t}), or lambda21 t e^{lambda1 t} when lambda1=lambda2.`

`[build-check]` The ODE system's closed-form solution (both cases) is checked against a numerical ODE solver (SciPy RK45) to better than `2e-12` at every sampled maturity.

**One-factor Vasicek** (the case the verification script exercises, in its own `a, b, sigma` letters rather than chapter 10's two-factor notation above): `dR(t) = (a - bR(t)) dt + sigma dW(t)`, bond price `B(t,T) = exp{-R(t)C(t,T) - A(t,T)}` via the Hull-White ODE system in `references/sde-pde-and-feynman-kac.md`, specialized to constant coefficients. `[script]` Independently re-derived: an exact-step short-rate sampler is checked against the Vasicek mean/variance formulas in `references/brownian-motion-and-ito-calculus.md`, then the bond price (computed by high-precision quadrature) is checked against Monte Carlo integration of the simulated short-rate path.

**Two-factor CIR**:

`dY1=(mu1-lambda11 Y1-lambda12 Y2)dt+sqrt(Y1)dW1~; dY2=(mu2-lambda21 Y1-lambda22 Y2)dt+sqrt(Y2)dW2~; R=delta0+delta1 Y1+delta2 Y2. C1'=-lambda11 C1-lambda21 C2-(1/2)C1^2+delta1; C2'=-lambda12 C1-lambda22 C2-(1/2)C2^2+delta2; A'=mu1 C1+mu2 C2+delta0.`

No closed form exists, only the Riccati ODE system itself, and (unlike the Vasicek case, where independence of the two driving Brownian motions is derived) independence of the two CIR factors' driving Brownian motions is assumed outright by the model rather than derived. `[book-only]`, no independent check performed.

**One-factor CIR**: `dR(t) = (a - bR(t)) dt + sigma sqrt(R(t)) dW(t)`, bond price via the Riccati-ODE closed form in `references/sde-pde-and-feynman-kac.md`'s companion file. `[script]` Independently re-derived under both a Feller-condition-satisfied parameter set (`2a/sigma^2 >= 1`) and a Feller-condition-violated one, using an exact noncentral-chi-square short-rate sampler (Glasserman's scheme); the short rate's nonnegativity is confirmed to hold exactly under the exact sampler, in contrast to a full-truncation Euler scheme shown for comparison.

**Two-factor mixed model** (one Vasicek-type factor, one CIR-type factor):

`dY1=(mu-lambda1 Y1)dt+sqrt(Y1)dW1~; dY2=-lambda2 Y2 dt+sigma21 sqrt(Y1)dW1~+sqrt(alpha+beta Y1)dW2~; R=delta0+delta1 Y1+delta2 Y2.`

The book sets up this SDE and the corresponding bond-pricing PDE but leaves the PDE's reduction to an ODE system as an exercise; that reduction is not reproduced here. `[book-only]`.

## Heath-Jarrow-Morton (HJM)

HJM models the entire forward-rate curve `f(t,T)` directly, rather than a finite-dimensional short-rate state. The forward rate recovers the bond price and short rate:

`f(t,T) = -d/dT log B(t,T); B(t,T) = exp(-int_t^T f(t,v) dv); R(t) = f(t,t)`

and its real-world dynamics propagate into the bond price's own dynamics:

`df(t,T)=alpha(t,T)dt+sigma(t,T)dW(t); alpha*(t,T)=int_t^T alpha(t,v)dv, sigma*(t,T)=int_t^T sigma(t,v)dv; dB(t,T)=B(t,T)[R(t)-alpha*(t,T)+(1/2)(sigma*(t,T))^2]dt-sigma*(t,T)B(t,T)dW(t)`

The no-arbitrage (drift) condition (Theorem 10.3.1, sufficiency proved; necessity only informally asserted on the pages this skill draws from):

`alpha(t,T) = sigma(t,T) * [ sigma*(t,T) + Theta(t) ], for some Theta(t) not depending on T. When sigma(t,T)!=0: Theta(t)=alpha(t,T)/sigma(t,T)-sigma*(t,T)`

and the risk-neutral forward-rate and bond-price dynamics with that drift substituted in (Theorem 10.3.2):

`df(t,T)=sigma(t,T)sigma*(t,T)dt+sigma(t,T)dW~(t); dB(t,T)=R(t)B(t,T)dt-sigma*(t,T)B(t,T)dW~(t); B(t,T)=[B(0,T)/D(t)]*exp{-int_0^t sigma*(u,T)dW~(u)-(1/2)int_0^t (sigma*(u,T))^2 du}`

`[script]` For the one-factor case `sigma(t,T) = sigma*e^{-b(T-t)}` (which reduces to Vasicek/Hull-White, per the chapter's own worked check):

`C(t,T)=(1/b)(1-e^{-b(T-t)}), sigma(t,T)=sigma*e^{-b(T-t)}, sigma*(t,T)=(sigma/b)(1-e^{-b(T-t)}); both sides of the HJM identity reduce to (sigma^2/b)(e^{-b(T-t)}-e^{-2b(T-t)}) = sigma(t,T)*sigma*(t,T)`

this drift condition is independently re-derived two ways: algebraically, confirming it reduces to this closed-form Vasicek reduction to machine precision, and by simulation, confirming the resulting discounted bond price is a martingale; a zero-drift negative control correctly breaks the martingale property.

PCA/historical calibration of the volatility function (10.3.6) estimates a calibrated aggregate volatility function of time-to-maturity from the leading eigenvector of a historical covariance matrix of forward-rate changes, `C = (1/J) D^T D`. `[book-only]`.

## Forward LIBOR and the Black caplet formula

Forward LIBOR is defined from bond prices by:

`1+delta*L(t,T) = B(t,T)/B(t,T+delta); L(t,T) = [B(t,T)-B(t,T+delta)] / [delta*B(t,T+delta)]`

and backset LIBOR pricing (Theorem 10.4.1) gives the value of a floating-rate payment:

`S(t) = B(t,T+delta)*L(t,T) for 0<=t<=T; S(t) = B(t,T+delta)*L(T,T) for T<=t<=T+delta`

Simply-compounded forward LIBOR avoids the continuously-compounded forward rate's log-normal explosion problem. Its driftless SDE under its own associated forward measure gives the Black caplet price (Theorem 10.4.2) for a caplet with cash strike `K` (equivalently rate strike `K' = K/(delta*notional)`), tenor `delta`, aggregate volatility `gamma(t,T)`:

`Price = B(0,T+delta)*[L(0,T)*N(d+) - K*N(d-)]; d+/- = [log(L(0,T)/K) +/- (1/2)*int_0^T gamma^2(t,T)dt] / sqrt(int_0^T gamma^2(t,T)dt)`

`[build-check]` Checked via a `2*10^7`-path Monte Carlo simulation of the driftless forward-LIBOR SDE under the forward measure, matching the closed form to within Monte Carlo error for a representative parameter set (`L(0,T)=0.03, K=0.028, gamma=0.25, T=2`).

The companion bond-volatility/forward-LIBOR-volatility relation used to connect this model back to an HJM-style curve:

`gamma(t,T) = { [1+delta*L(t,T)] / [delta*L(t,T)] } * [ sigma*(t,T+delta) - sigma*(t,T) ]`

and the requirement that a bond's integrated volatility vanish at its own maturity, used to build a recursive, single-Brownian-motion construction of a whole consistent forward-LIBOR curve across multiple tenors (10.4.6):

`lim_{t up to T_j} sigma*(t,T_j) = sigma*(T_j,T_j) = 0;  sigma*(t,T_{j+1}) = sigma*(t,T_j) + delta*gamma(t,T_j)*L(t,T_j)/(1+delta*L(t,T_j)),  for T_{j-1}<=t<T_j`

with the change of forward measure across tenors handled by

`dW~^{T_{j+1}}(t) = -[ sum_{i=j+1}^{n} delta*gamma(t,T_i)*L(t,T_i)/(1+delta*L(t,T_i)) ] dt + dW~^{T_{n+1}}(t)`

This curve-construction argument leaves some volatility choices between tenor dates essentially arbitrary, by the book's own explicit caveat, and is `[book-only]` here.

## Flagged as genuinely uncertain

- A square-root branch choice in the two-factor Vasicek canonical-form lemma's proof is read clearly and consistently, but the book's own prose motivation for why that particular branch is correct (beyond the algebraic verification) is this skill's own gloss, not a restatement of an explicit book explanation.
