# American options: optimal stopping and free boundaries

See `SKILL.md` for the shared notation block and tags. Everything below is `[book-only]` unless marked otherwise.

## When to use this file

Use this file for American-style (early-exercisable) derivatives: when early exercise can be optimal, the perpetual American put's closed form, the finite-expiration free-boundary problem, smooth pasting, and the specific no-dividend result that collapses American pricing back to the European formula for calls.

## Stopping times and the exercise decision

A stopping time `tau` is a random time such that the event `{tau <= t}` is `F(t)`-measurable for every `t` -- the decision to stop (exercise) by time `t` can depend only on information available by time `t`, not on the future. For risk-neutral stock dynamics

`dS(t) = r S(t) dt + sigma S(t) dW~(t), with r, sigma > 0 constant and W~ a Brownian motion under the risk-neutral measure P~`

an American derivative security's price is the supremum over stopping times of the expected discounted payoff if exercised at `tau`; for a perpetual put:

`v*(x) = sup over stopping times tau of E~[ e^{-r tau} (K - S(tau)) ], with S(0) = x, and the term interpreted as 0 when tau = infinity`

The stopping set (where immediate exercise is optimal) and the continuation set (where it is better to wait) partition the state space into two regions; their common boundary is the exercise boundary. At the boundary, the option's value must meet the intrinsic payoff smoothly (smooth pasting): the value function and its derivative, not just its value, must match the payoff function there.

## The perpetual American put

The exercise decision reduces to choosing a single constant exercise level `L` and exercising the first time the stock falls to `L`. The value of exercising at the first passage to a fixed level uses the Laplace transform of a drifted Brownian motion's first-passage time:

`X(t) = mu t + W~(t); tau_m = inf{t >= 0 : X(t) = m}, m > 0; then E~[e^{-lambda tau_m}] = exp{ -m( -mu + sqrt(mu^2 + 2 lambda) ) } for every lambda > 0, interpreted as 0 when tau_m = infinity`

giving, for a fixed exercise level `L`:

`v_L(x) = K - x for 0 <= x <= L; v_L(x) = (K - L) (x / L)^{-2r / sigma^2} for x >= L`

Optimizing over `L` gives the optimal exercise level

`L* = [ 2r / (2r + sigma^2) ] * K`

and the resulting perpetual put price, with smooth pasting automatically satisfied at `L*`:

`v_{L*}(x) = K - x for 0 <= x <= L*; v_{L*}(x) = (K - L*) (x / L*)^{-2r/sigma^2} for x >= L*; and v_{L*}'(L* minus) = v_{L*}'(L* plus) = -1`

equivalently stated via the linear complementarity conditions:

`v(x) >= (K-x)^+ for all x >= 0; r v(x) - r x v'(x) - (1/2) sigma^2 x^2 v''(x) >= 0 for all x >= 0; and for each x >= 0, equality holds in at least one of the two`

`[build-check]` This closed form is checked against an independent Monte Carlo simulation (using a Brownian-bridge correction for discrete-monitoring bias in detecting first passage) and against a Cox-Ross-Rubinstein binomial lattice solver; the optimality of `L*` itself (that no other constant exercise level does better) is separately confirmed; and the linear complementarity conditions are confirmed to hold to finite-difference/grid precision. The continuous-dividend-yield extension of this same formula is also checked against an independent Monte Carlo simulation.

## The finite-expiration American put

For a put with a finite expiration `T`, the exercise boundary is itself an unknown function of time, `x = L(T-t)`, and the pricing problem becomes a genuine free-boundary PDE system:

`v(t,x) >= (K-x)^+; r v - v_t - r x v_x - (1/2) sigma^2 x^2 v_xx >= 0 for t < T, with equality in one or the other (or both) at each (t,x); v(T,x) = (K-x)^+; limit as x -> infinity of v(t,x) = 0; v_x(t, L(T-t) minus) = v_x(t, L(T-t) plus) = -1 for t < T, where x = L(T-t) is the exercise boundary (with L(0) = K, and the smooth-pasting equality failing only at t = T itself)`

No closed form exists for `L(T-t)` in the finite-expiration case; it is characterized by this system and solved numerically in practice (the chapter names the Longstaff-Schwartz and Tsitsiklis-Van Roy regression-based Monte Carlo methods as standard numerical approaches, without reproducing their algorithms here).

## American call without dividends equals the European call

A clean, widely-used consequence (Merton's theorem):

`If h >= 0 is convex with h(0) = 0, then e^{-rt} h(S(t)) is a submartingale, so the American and European prices of a claim paying h(S) at exercise or expiration coincide. For h(x) = (x-K)^+: c(t,x) = x N(d_+(T-t,x)) - K e^{-r(T-t)} N(d_-(T-t,x)), with d_pm(tau,x) = [ log(x/K) + (r pm (1/2) sigma^2) tau ] / (sigma sqrt(tau))`

on a non-dividend-paying stock, so early exercise is never optimal for a plain call. `[build-check]` The general convexity inequality behind this argument,

`If h is convex on [0, infinity) with h(0) = 0, then h(lambda x) <= lambda h(x) for every x >= 0 and every lambda in [0,1]`

is confirmed as a deterministic identity. With discrete dividends, this equivalence breaks and the book gives a backward recursive algorithm for the American call price across the dividend dates:

`Dividend dates 0 = t_0 < t_1 < ... < t_n < T, proportional payouts a_j in (0,1), S(t_j) = (1-a_j) S(t_j minus). On [t_n,T): c_n solves the plain Black-Scholes-Merton PDE with terminal data c_n(T,x) = (x-K)^+. At each dividend date t_k, h_k(x) = max{ x-K, c_k(t_k, (1-a_k) x) }, using the pricing function defined on the interval that starts at t_k. On [t_{j-1}, t_j): the function c_{j-1}(t,x) solves d c_{j-1}/dt + r x d c_{j-1}/dx + (1/2) sigma^2 x^2 d^2 c_{j-1}/dx^2 = r c_{j-1}, with terminal condition c_{j-1}(t_j, x) = h_j(x)`

`[build-check]` checked against an independent Monte Carlo simulation of the discrete-dividend model.

## A confirmed misprint worth flagging explicitly

The book's own printed summary of this discrete-dividend backward recursion states the recursion should "solve recursively for `j = n, n-1, ..., 0`." This is a genuine error in the book's own printed text: the recursion as defined above can only terminate at `j=1`, not `j=0`, given how `c_{j-1}` is indexed relative to `h_j`. This is confirmed as an error in the book itself after a high-resolution re-read, not a transcription mistake on this skill's part.

## General optional sampling

`X submartingale implies E[X(t and tau)] <= E[X(t)]; X supermartingale implies E[X(t and tau)] >= E[X(t)]; X martingale implies E[X(t and tau)] = E[X(t)], where t and tau denotes the minimum of t and tau`

for a bounded stopping time `tau`. This is recorded here as book content; it is not a separate numerically checkable claim, but it is the tool that justifies every stopping-time pricing argument above.
