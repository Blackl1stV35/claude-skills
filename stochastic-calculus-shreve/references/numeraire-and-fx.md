# Change of numeraire, forward measures, and FX options

See `SKILL.md` for the shared notation block and tags. Everything below is `[book-only]` unless marked otherwise. Note on this chapter's own notation (kept as the chapter itself uses it): `P~` is the domestic risk-neutral measure; `P~^f` the foreign risk-neutral measure; `P~^T` the `T`-forward measure; `P~^(N)` risk-neutral objects for a general numeraire `N`; `P~^S` risk-neutral objects with asset `S` as numeraire. A centered `*` denotes either ordinary multiplication or, between two vectors, the Euclidean dot product. `N(.)` as a function is the standard normal CDF; `N(t)` as a process (in the general-numeraire subsection only) is a generic numeraire asset price -- the book itself overloads this symbol.

## When to use this file

Use this file when a pricing problem is cleaner under a different "unit of account" than cash -- most commonly, FX option pricing (where the natural numeraire is a foreign money-market account or bond) and pricing under a stochastic interest rate (where switching to the `T`-forward measure removes the discount factor from inside the expectation).

## Change of numeraire, in general

Given any traded numeraire asset `N`, its price admits a stochastic representation under the risk-neutral measure (Theorem 9.2.1):

`dN(t) = R(t)N(t)dt + N(t)v(t)*dW~(t);  d(D(t)N(t)) = D(t)N(t)v(t)*dW~(t);  D(t)N(t) = N(0)exp{ integral_0^t v(u)*dW~(u) - (1/2)integral_0^t ||v(u)||^2 du };  N(t) = N(0)exp{ integral_0^t v(u)*dW~(u) + integral_0^t (R(u) - (1/2)||v(u)||^2) du }`

Switching the numeraire to `N` changes the pricing measure (Theorem 9.2.2):

`W~^(N)_j(t) = -integral_0^t v_j(u)du + W~_j(t), j=1..d;  P~^(N)(A) = (1/N(0)) * integral_A D(T)N(T) dP~ for A in F;  E~^(N)[X] = (1/N(0)) E~[X D(T)N(T)];  E~^(N)[Y|F(s)] = (1/(D(s)N(s))) E~[Y D(t)N(t) | F(s)] for F(s)-measurable Y, 0<=s<=t<=T`

and for a second traded asset `S`, its price relative to the new numeraire is driftless:

`S^(N)(t) = S(t)/N(t);  dS^(N)(t) = S^(N)(t) [sigma(t) - v(t)] * dW~^(N)(t)`

This "volatilities subtract" rule is the single mechanical fact underlying every change-of-numeraire computation in this file and in the Asian-option numeraire switch in `references/exotic-options.md`.

## Two-currency (FX) models

With domestic and foreign risk-neutral measures both defined relative to their own money-market accounts, a market-price-of-risk system fixes the domestic risk-neutral measure for foreign-currency-denominated assets:

`sigma1(t)*Theta1(t) = alpha(t) - R(t);   sigma2(t)*rho(t)*Theta1(t) + sigma2(t)*sqrt(1-rho(t)^2)*Theta2(t) = R^f(t) - R(t) + gamma(t)`

The exchange rate `Q(t)` (domestic value of one unit of foreign currency) and Siegel's exchange rate paradox -- naively inverting `Q` introduces a convexity correction term equal to the exchange rate's own squared volatility:

`dQ(t) = Q(t)[(R(t)-R^f(t))dt + sigma2(t)dW~3(t)]  (domestic risk-neutral);  d(1/Q(t)) = (1/Q(t))[(R^f(t)-R(t)+sigma2(t)^2)dt - sigma2(t)dW~3(t)]  (same measure, via Ito on f(x)=1/x);  d(1/Q(t)) = (1/Q(t))[(R^f(t)-R(t))dt - sigma2(t)dW~3^f(t)]  (foreign risk-neutral measure, using dW~3^f = -sigma2*dt + dW~3)`

The forward exchange rate and its reciprocal-currency counterpart are genuine reciprocals of one another:

`F = e^{(r-r^f)T} * Q(0)  (domestic-currency forward price of 1 unit of foreign currency);  F^f = e^{(r^f-r)T} * (1/Q(0)) = 1/F  (foreign-currency forward price of 1 unit of domestic currency)`

## Garman-Kohlhagen formula for FX options

`[build-check]` A call option to buy one unit of foreign currency at strike `K` (in domestic currency):

`Price = e^{-r^f*T} Q(0) N(d_+) - e^{-r*T} K N(d_-);  d_+/- = (1/(sigma2*sqrt(T))) [ log(Q(0)/K) + (r - r^f +/- (1/2) sigma2^2) T ]`

This is shown to be an exact reparametrization of the ordinary Black-Scholes formula (treat the foreign risk-free rate as a continuous dividend yield on the exchange rate "stock"), confirmed to be bit-identical across parameter sets, and cross-checked against Monte Carlo simulation. Exchange rate put-call duality follows from the reciprocal relationship above:

`(foreign-currency value of call struck at K on domestic currency) = K * (foreign-currency value of put struck at 1/K on foreign currency), where call value = E~^f[D^f(T)(1/Q(T)-K)^+] and put value (in foreign currency) = (1/Q(0)) E~[D(T)(1/K - Q(T))^+]`

## The `T`-forward measure

The forward price and the `T`-forward measure (using the zero-coupon bond `B(t,T)` as numeraire):

`B(t,T) = (1/D(t)) E~[D(T)|F(t)], B(T,T)=1;  V(t) = S(t) - K*B(t,T)  (value of forward struck at K);  For_S(t,T) = S(t)/B(t,T)`
`P~^T(A) = (1/B(0,T)) * integral_A D(T) dP~;  W~^T(t) = integral_0^t sigma*(u,T) du + W~(t) is a P~^T Brownian motion, where sigma*(t,T) is (minus) the bond's volatility process from d(D(t)B(t,T)) = -sigma*(t,T) D(t)B(t,T) dW~(t);  V(t) = B(t,T) * E~^T[V(T)|F(t)]`

removing the (possibly random, if the short rate is stochastic) discount factor from inside the expectation entirely -- this is the valuation shortcut the `T`-forward measure exists to provide. `[build-check]` Checked under a stochastic, correlated Vasicek short rate for both a forward contract and a nonlinear (call-type) payoff; a negative control that skips the measure change and discounts naively inside the expectation correctly fails.

Theorem 9.4.2 extends the Black-Scholes-type formula itself to a random, correlated short rate, using the `T`-forward measure and an aggregate volatility term:

`dFor_S(t,T) = sigma * For_S(t,T) * dW~^T(t), sigma constant;  V(t) = S(t)N(d_+(t)) - K*B(t,T)*N(d_-(t));  d_+/-(t) = (1/(sigma*sqrt(T-t))) [ log(For_S(t,T)/K) +/- (1/2) sigma^2 (T-t) ];  hedge: hold N(d_+(t)) shares of S, short K*N(d_-(t)) T-maturity zero-coupon bonds`

`[build-check]` Checked to collapse to the ordinary Black-Scholes formula to floating-point precision when the short-rate volatility is set to zero (recovering the constant-rate case exactly).

## Flagged: cross-references not independently re-read in this pass

Several results this chapter cites from elsewhere in the book without rereading the originals on the pages this skill draws from (Levy's characterization of Brownian motion, the multidimensional Girsanov/Martingale Representation theorems, the Second Fundamental Theorem, the dividend-adjusted Black-Scholes formulas) are covered independently in `references/brownian-motion-and-ito-calculus.md` and `references/risk-neutral-pricing-and-completeness.md`; treat this file's use of them as consistent with, but not a substitute for, those files' own tiering.
