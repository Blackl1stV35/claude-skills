# Jump processes and jump-diffusion pricing

See `SKILL.md` for the shared notation block and tags. Everything below is `[book-only]` unless marked otherwise. Note: this chapter's own notation uses Unicode Greek letters directly (λ, σ, θ, α, β, Γ, Δ, φ) rather than the plain-text spellings used in most other chapters; quoted formulas below preserve that as printed. Also note `N(t)` here denotes a Poisson counting process, not the normal CDF used elsewhere in this skill.

## When to use this file

Use this file when a model needs discontinuous jumps, not just continuous diffusion: Poisson and compound Poisson processes, the jump-aware Ito-Doeblin formula, change of measure for jump intensities, and pricing/hedging a European call when the underlying can jump.

## Poisson and compound Poisson processes

A Poisson process `N(t)` with intensity `λ` is built from iid Exponential(`λ`) interarrival times; its increments over disjoint intervals are independent and Poisson-distributed (Theorem 11.2.3):

`P{N(t)-N(s)=k} = [λ^k (t-s)^k / k!] e^(-λ(t-s)),  k=0,1,2,...,  for 0≤s<t`
`E[N(t)-N(s)] = λ(t-s);  Var[N(t)-N(s)] = λ(t-s)`

`N(t)` itself is not a martingale (it only increases); subtracting its linear trend gives the compensated Poisson process, which is a martingale (Theorem 11.2.4):

`M(t) = N(t) - λt  satisfies  E[M(t) | F(s)] = M(s)  for all s<t`

A compound Poisson process attaches an iid random size `Y_i` to each arrival (11.3.1, Theorem 11.3.1):

`Q(t) = Σ_{i=1}^{N(t)} Y_i,  with Y_i iid, independent of N(t), β = E[Y_i];  E[Q(t)] = βλt;  Q(t) - βλt is a martingale`

with moment generating function (11.3.2):

`φ_Q(t)(u) = E[e^(uQ(t))] = exp{ λt (φ_Y(u) - 1) },  where φ_Y(u) = E[e^(uY_i)]`

When the jump size can only take finitely many values, such a process has exactly the same law as a sum of independent ordinary Poisson processes (Theorem 11.3.3/Corollary 11.3.4):

`If P{Y_i=y_m}=p(y_m), m=1..M, Σp(y_m)=1, then Q(t)=Σ_{i=1}^{N(t)} Y_i has the same distribution as Σ_{m=1}^M y_m·N̄_m(t), where N̄_1,...,N̄_M are independent Poisson processes and N̄_m has intensity λ·p(y_m)`

`[build-check]` The compound-Poisson moment generating function is checked by simulation (2,000,000 paths) against the closed form for both normal and exponential jump sizes; the compensated-Poisson martingale property is checked by two independent simulation constructions.

## Stochastic calculus for jump processes

Quadratic and cross variation decompose cleanly into a continuous-path term plus a pure-jump term (Theorem 11.4.7):

`[X,X](T) = ∫_0^T Γ²(s)ds + Σ_{0<s≤T}(ΔJ(s))²;   [X1,X2](T) = ∫_0^T Γ1(s)Γ2(s)ds + Σ_{0<s≤T}ΔJ1(s)ΔJ2(s);   in particular [W,M](t)=0 for a Brownian motion W and a compensated Poisson process M on the same filtration`

A direct corollary is that the cross variation between any continuous process and any pure-jump process is always zero -- the key fact behind the independence of a Brownian motion and a Poisson process on a shared filtration. A stochastic integral against a jump process needs its integrand to be left-continuous, not merely adapted, for the integral to remain a martingale when the integrator is a martingale -- a left-continuous integrand cannot "see" and react to a jump at the very instant it occurs, which is exactly what a right-continuous integrand can do, breaking the martingale property.

The jump-aware Ito-Doeblin formula (Theorem 11.5.1) applies the ordinary formula to the continuous part of `X`, then adds back the exact (not linearized) change in `f` at every actual jump:

`f(X(t)) = f(X(0)) + ∫_0^t f'(X^c(s))dX^c(s) + (1/2)∫_0^t f''(X^c(s))dX^c(s)dX^c(s) + Σ_{0<s≤t}[f(X(s))-f(X(s-))]`

A worked corollary (11.5.3): a Brownian motion and a Poisson process relative to the same filtration must be independent, shown by building a candidate joint-moment-generating-function process and confirming it is a martingale:

`Y(t) = exp{u1 W(t) + u2 N(t) - (1/2)u1² t - λ(e^(u2)-1)t}  is a martingale with Y(0)=1, so  E[e^(u1 W(t)+u2 N(t))] = exp{(1/2)u1² t}·exp{λt(e^(u2)-1)} = E[e^(u1 W(t))]·E[e^(u2 N(t))]`

The Doleans-Dade (stochastic) exponential solving `dZ=Z(t-)dX(t)`, `Z(0)=1` (Corollary 11.5.6), compounds proportional jumps multiplicatively rather than adding them:

`Z^X(t) = exp{ X^c(t) - (1/2)[X^c,X^c](t) } · Π_{0<s≤t} (1+ΔX(s)),  solving  dZ^X(t) = Z^X(t-)dX(t),  Z^X(0)=1`

## Change of measure for jump processes

Paralleling Girsanov's theorem for Brownian motion, a Poisson process's intensity can be changed to any other positive intensity by a Radon-Nikodym density process (Theorem 11.6.2, density 11.6.1):

`Z(t) = e^((λ-λ̃)t) (λ̃/λ)^(N(t));  dP̃ = Z(T)dP on F(T);  under P̃, N(t) is Poisson with intensity λ̃`

and the same idea extends (Theorems 11.6.5, 11.6.7, 11.6.9, 11.6.10) to simultaneously reweighting a compound Poisson process's intensity and jump-size distribution, and to doing so alongside an ordinary Girsanov shift of an independent Brownian motion, with the restriction that a measure change cannot make a previously-impossible jump size possible.

## Pricing a European call under jump risk

**Single Poisson jump source (complete market).** With the stock modeled as a geometric Poisson process, a risk-neutral measure exists uniquely whenever the implied risk-neutral intensity is strictly positive (11.6.8 and surrounding arbitrage argument):

`λ̃ = λ - (α-r)/σ  must satisfy λ̃>0,  i.e. λ > (α-r)/σ  when σ>0 (inequality reverses in direction of the resulting arbitrage trade when -1<σ<0)`

If it is not, the model admits an explicit one-sided arbitrage. The resulting call price (11.7.3) is an explicit Poisson-weighted mixture over the number of remaining jumps before expiry, satisfying a differential-difference equation (11.7.9):

`c(t,x) = Σ_{j=0}^∞ ( x·e^(-λ̃σ(T-t))·(σ+1)^j - K·e^(-r(T-t)) )^+ · [λ̃^j (T-t)^j / j!]·e^(-λ̃(T-t));   -r·c + c_t + (r-λ̃σ)x·c_x + λ̃[c(t,(σ+1)x) - c(t,x)] = 0,  with  c(T,x) = (x-K)^+`

`[build-check]` The differential-difference PDE residual is checked by finite differences at several parameter sets, including `σ<0`, to residuals of order `1e-9` relative to the price. The exact replicating hedge in this complete-market case (11.7.14-11.7.15) is not the continuous-case delta but a secant-slope ratio:

`Γ(t) = [ c(t,(σ+1)S(t)) - c(t,S(t)) ] / (σ·S(t))`

the book confirms this hedge's self-financing portfolio matches the option's payoff exactly along simulated sample paths.

**Brownian motion plus compound Poisson jumps (generally incomplete market).** With both a Brownian component and compound-Poisson jumps restricted to `M` fixed possible sizes (Theorem 11.7.3, eqs. 11.7.18-11.7.19):

`dS(t) = (α-βλ)S(t)dt + σS(t)dW(t) + S(t-)dQ(t);   S(t) = S(0)·exp{σW(t) + (α-βλ-σ²/2)t} · Π_{i=1}^(N(t)) (Y_i+1)`

A single market-price-of-risk equation (11.7.25-11.7.26) relates the Brownian risk price and all `M` risk-neutral jump intensities to the real-world excess return:

`α - r = σθ + Σ_{m=1}^M (λ_m - λ̃_m) y_m   (one linear equation in the M+1 unknowns θ, λ̃_1,...,λ̃_M)`

with `M=1` this pins down a unique risk-neutral measure, but for `M>=2` the equation under-determines the unknowns, so in general the market is incomplete with infinitely many consistent risk-neutral measures (restorable to uniqueness only by adding one more independently traded security per additional jump size).

Delta-only hedging in this incomplete case leaves a structured, convexity-driven residual (11.7.38-11.7.39 and surrounding discussion):

`With Γ(t)=c_x(t,S(t)): between jumps, d[e^(-rt)c(t,S(t)) - e^(-rt)X(t)] < 0; at a jump of size y_m, c(t,(y_m+1)S(t-)) - c(t,S(t-)) > y_m·S(t-)·c_x(t,S(t-)); and E[e^(-rt)c(t,S(t))] = E[e^(-rt)X(t)] for all t`

because the call price is strictly convex in the stock price, the hedge portfolio drifts ahead of the option's value between jumps and falls behind at every jump, the two effects exactly canceling in expectation under the risk-neutral measure used to build the hedge, but never canceling on any single realized path. `[book-only]`; the governing inequalities are a direct consequence of strict convexity rather than a separate numerically checked claim in this pass, beyond the illustrative simulation runs the book itself describes.

## A confirmed printing error

The book's own displayed reconstruction identity for the finitely-many-jump-sizes decomposition (near eq. 11.3.6) is printed with a summation index starting at `i=0`, but the chapter's own indexing convention for jump sizes starts at `Y_1` (there is no `Y_0` defined anywhere in the chapter). This is confirmed, after a direct re-read of the surrounding pages, to be a genuine error in the book's own printed text, with the correct lower index being `i=1`.
