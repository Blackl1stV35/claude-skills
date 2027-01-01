# Risk-neutral pricing, Girsanov's theorem, and market completeness

See `SKILL.md` for the shared notation block and tags. Everything below is `[book-only]` unless marked otherwise.

## When to use this file

Use this file for: the Black-Scholes-Merton closed form and Greeks; why discounting a stock's price and reweighting the measure removes the drift; the Martingale Representation Theorem and what it has to do with being able to hedge at all; the two Fundamental Theorems of Asset Pricing and what "no solution / one solution / many solutions" to the market-price-of-risk equation means for arbitrage and completeness; dividend-paying stocks; and forward versus futures prices.

## The Black-Scholes-Merton closed form and Greeks

`[script]` For a European call with strike `K`, maturity `T`, constant rate `r`, constant volatility `sigma`, at calendar time `t` with stock price `x`:

`tau=T-t; d-(tau,x) = (1/(sigma sqrt(tau)))[log(x/K) + (r - sigma^2/2) tau]; d+(tau,x) = d-(tau,x) + sigma sqrt(tau); c(t,x) = x N(d+(tau,x)) - exp(-r tau) K N(d-(tau,x))`

The Greeks, in the book's calendar-time convention (`c_t`, not a time-to-maturity derivative):

`delta: c_x(t,x) = N(d_plus(T-t,x)); theta: c_t(t,x) = -r K exp(-r(T-t)) N(d_minus(T-t,x)) - (sigma x / (2 sqrt(T-t))) N'(d_plus(T-t,x)); gamma: c_xx(t,x) = N'(d_plus(T-t,x)) / (sigma x sqrt(T-t))`

Vega and rho are not displayed as numbered equations in the book on the pages this skill draws from; the verification script includes them as ordinary Black-Scholes vega and rho formulas (vega `= x*n(d+)*sqrt(tau)`, rho `= K*tau*exp(-r*tau)*N(d-)`), not as book-sourced closed forms.

All of the above, including vega and rho, are independently re-derived by `scripts/verify_closed_forms.py` against finite differences of the closed form and against two independent Monte Carlo estimators of the price and delta (pathwise, and bump-and-revalue with common random numbers).

Put-call parity, `f(t,x) = x - exp(-r(T-t)) K`, with `f(t,x) = c(t,x) - p(t,x)`, holds regardless of which model produced `c` and `p`, provided both are European with the same strike and maturity; under Black-Scholes-Merton specifically, `p(t,x) = K exp(-r(T-t)) N(-d_minus(T-t,x)) - x N(-d_plus(T-t,x))`.

## Girsanov's theorem and the risk-neutral measure

A stock following `dS(t) = alpha(t) S(t) dt + sigma(t) S(t) dW(t)` under the real-world measure `P` has discount rate `R(t)` and market price of risk `Theta(t) = (alpha(t)-R(t))/sigma(t)`, giving

`d(D(t)S(t)) = sigma(t) D(t) S(t)[Theta(t) dt + dW(t)] = sigma(t) D(t) S(t) dW~(t); under P~, dS(t) = R(t) S(t) dt + sigma(t) S(t) dW~(t)`

so the discounted price has drift `sigma(t) D(t) S(t) Theta(t)`, not zero, under `P` -- removing that drift (making the discounted price a martingale, the property that justifies calling the new measure "risk-neutral") is exactly what Girsanov's theorem (Theorem 5.2.3) does, via the Radon-Nikodym derivative process

`Z(t) = exp{ -int_0^t Theta(u) dW(u) - (1/2) int_0^t Theta(u)^2 du }; W~(t) = W(t) + int_0^t Theta(u) du; Z = Z(T); P~(A) = int_A Z dP; under P~, W~ is a Brownian motion`

`[script]` This is re-derived by pricing the same European call three independent ways: real-world Monte Carlo reweighted by the simulated `Z(T)`, direct risk-neutral Monte Carlo, and the closed form -- all three agree, while an unweighted real-world average (included as a negative control) correctly disagrees by a large margin, confirming the reweighting step is load-bearing rather than a no-op.

The risk-neutral pricing formula for a derivative paying `V(T)` at time `T` is

`D(t) V(t) = E~[ D(T) V(T) | F(t) ]; V(t) = E~[ exp(-int_t^T R(u) du) V(T) | F(t) ], 0<=t<=T`

and applying this to a call payoff with `S(T)` log-normal under `P-tilde` recovers the same closed form above -- the risk-neutral route and the PDE/hedging route in `references/brownian-motion-and-ito-calculus.md` are two derivations of the identical formula.

## Martingale Representation Theorem and exact replication

The Martingale Representation Theorem (one Brownian motion, Theorem 5.3.1 and Corollary 5.3.2) states that any martingale relative to a Brownian filtration can be written as a constant plus an Ito integral against that same Brownian motion:

`M(t) = M(0) + int_0^t Gamma(u) dW(u); if M~(t) is a P~-martingale (Girsanov setup), M~(t) = M~(0) + int_0^t Gamma~(u) dW~(u)`

and the replicating hedge ratio this produces is

`Delta(t) = Gamma~(t) / (sigma(t) D(t) S(t))`

This is the theorem that turns "a risk-neutral price exists" into "a replicating trading strategy exists," which is what makes the risk-neutral price the option's actual no-arbitrage price rather than merely a convenient expectation.

For more than one Brownian motion and more than one traded stock, Girsanov (Theorem 5.4.1) and the Martingale Representation Theorem (Theorem 5.4.2) both generalize:

`Z(t) = exp{ -int_0^t Theta(u)·dW(u) - (1/2) int_0^t ||Theta(u)||^2 du }; W~(t) = W(t) + int_0^t Theta(u) du (componentwise); under P~, W~ is a d-dimensional Brownian motion`
`M(t) = M(0) + int_0^t Gamma(u)·dW(u); M~(t) = M~(0) + int_0^t Gamma~(u)·dW~(u)`
`dS_i = alpha_i S_i dt + S_i Sum_j sigma_ij dW_j; sigma_i = sqrt(Sum_j sigma_ij^2); B_i(t) = Sum_j int_0^t (sigma_ij(u)/sigma_i(u)) dW_j(u); dS_i = alpha_i S_i dt + sigma_i S_i dB_i; dB_i dB_k = rho_ik(t) dt, rho_ik(t) = (1/(sigma_i sigma_k)) Sum_j sigma_ij sigma_kj; Cov[B_i(t),B_k(t)] = E[int_0^t rho_ik(u) du]`

with the market price of risk becoming a vector `Theta_j(t)` satisfying, for each stock `i`,

`alpha_i(t) - R(t) = Sum_{j=1}^d sigma_ij(t) Theta_j(t), i=1..m; matrix form A x = b, A the m by d matrix of sigma_ij, x the Theta_j vector, b the (alpha_i - R) vector`

(one equation per traded stock, in as many unknowns as there are independent Brownian motions).

## The two Fundamental Theorems of Asset Pricing

First Fundamental Theorem, as commonly stated in the wider literature: a risk-neutral measure exists if and only if there is no arbitrage. Theorem 5.4.7 itself proves only one direction of this on the pages this skill draws from -- existence of a risk-neutral measure implies no arbitrage -- by a martingale argument. An arbitrage is a portfolio with `X(0)=0`, `X(T)>=0` `P`-almost-surely, and `P{X(T)>0}>0`. Since `P` and `P~` share the same null sets, `X(T)>=0` `P`-a.s. is equally `X(T)>=0` `P~`-a.s., so (as `D(T)>0` always) the discounted position `D(T)X(T)` is nonnegative `P~`-a.s.; the discounted portfolio value is also a martingale under the risk-neutral measure `P~`, so `E~[D(T)X(T)]=0`. A nonnegative random variable with zero mean must be zero almost surely (under whichever measure that mean is taken), which forces `D(T)X(T)=0`, hence `X(T)=0`, `P~`-a.s., i.e. `P~{X(T)>0}=0`. Applying the shared-null-sets fact a second time, now in the other direction, gives `P{X(T)>0}=0`, which contradicts the arbitrage requirement `P{X(T)>0}>0`. (The market-price-of-risk equations above answer a different question -- whether a risk-neutral measure exists at all, i.e. whether the converse direction can fail -- not how 5.4.7 itself is proved.) The converse (no arbitrage implies a risk-neutral measure exists) is illustrated for one explicit worked example rather than proved in general, and is known in the wider theory to need an extra no-free-lunch-type condition in continuous time (Delbaen-Schachermayer) beyond plain no-arbitrage. Treat the "iff" as the informal statement of the theorem's name, not as something these pages establish in full.

Second Fundamental Theorem (Theorem 5.4.9): given that a risk-neutral measure exists, it is unique if and only if the market is complete (every contingent claim can be replicated by trading the existing assets). The replicating-strategy side of this is itself a linear system:

`Gamma~_j(t)/D(t) = Sum_{i=1}^m Delta_i(t) S_i(t) sigma_ij(t), j=1..d; matrix form A^T y = c, y the (Delta_i S_i) vector, c the (Gamma~_j/D) vector. Model complete iff risk-neutral measure unique`

With `M` independent Brownian motions and `N` traded risky stocks plus the money-market account, the market-price-of-risk equations from the previous section are `N` linear equations in `M` unknowns: zero solutions means arbitrage (asserted by the book via this linear-algebra picture; like the First Fundamental Theorem's converse above, proved here only for one worked example rather than in general), exactly one solution means a complete market with a unique risk-neutral measure, more than one solution means an incomplete market with infinitely many consistent risk-neutral measures (the book's own illustration is a credit-derivative example with an un-hedgeable default risk). The "unique implies complete" direction of the proof is completed by the linear-algebra lemma in `references/probability-and-martingales.md`.

## Dividends and forward/futures prices

For a continuous dividend yield `a` (paid at rate `a` per unit time), `[book-only]`:

`dS = alpha S dt + sigma S dW - A S dt; under P~, dS = (R-A) S dt + sigma S dW~; constant sigma,r,a: d+-(tau,x) = (1/(sigma sqrt(tau)))[log(x/K) + (r-a +- sigma^2/2) tau]; c(t,x) = x exp(-a tau) N(d+(tau,x)) - exp(-r tau) K N(d-(tau,x))`

For a lump-sum (proportional) dividend paid at known dates `t_j` with payout fractions `a_j`, `[book-only]`:

`S(t_j) = (1-a_j) S(t_j-); under P~: S(T) = S(0) * Product_{j=0}^{n-1}(1-a_{j+1}) * exp{sigma W~(T) + (r-sigma^2/2) T}; price = S(0) Product(1-a_{j+1}) N(d+) - exp(-rT) K N(d-), d+- = (1/(sigma sqrt(T)))[log(S(0)/K) + Sum_j log(1-a_{j+1}) + (r +- sigma^2/2) T]`

The forward and futures prices, and the spread between them (`[book-only]`, eq. 5.6.11):

`B(t,T) = (1/D(t)) E~[D(T)|F(t)]; For_S(t,T) = S(t)/B(t,T); Fut_S(t,T) = E~[S(T)|F(t)]; constant r: For_S=Fut_S=exp(r(T-t))S(t); in general: For_S(0,T) - Fut_S(0,T) = (1/B(0,T)) Cov~(D(T),S(T))`

The forward and futures prices coincide when the interest rate is deterministic; in general (stochastic, correlated short rate) the covariance term above is the forward-futures price spread.

## Flagged as asserted rather than fully proved on the pages this skill draws from

- The general claim that "no solution to the market-price-of-risk equations implies arbitrage" is proved for one explicit example, not as a general theorem, on the pages this skill draws from.
- The converse of the First Fundamental Theorem (no arbitrage implies a risk-neutral measure exists) is noted to fail in continuous time without an additional technical condition beyond what is stated here.
