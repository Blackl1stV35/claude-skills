# Exotic options: barrier, lookback, and Asian

See `SKILL.md` for the shared notation block and tags. Everything below is `[book-only]` unless marked otherwise. Note: in this chapter's own notation, `delta_pm(tau,s)` denotes the usual Black-Scholes `d+/-` function (a different use of the letter `delta` from the Greek "delta" hedge ratio used elsewhere in this skill); quoted formulas below preserve the book's own naming.

## When to use this file

Use this file for path-dependent European-style payoffs: knock-out/knock-in barrier options, floating-strike lookback options, and average-price (Asian) options, including the specific, checkable discrete-monitoring correction a barrier-option implementation needs.

## Joint law of a drifted Brownian motion and its running maximum

The closed-form barrier and lookback formulas below both reduce to the same underlying fact: the joint density of a drifted Brownian motion `alpha*t + W(t)` and its running maximum `Mhat(T)` up to time `T` is known in closed form (Theorem 7.2.1):

`f(m,w) = [2(2m-w) / (T*sqrt(2*pi*T))] * exp{ alpha*w - 0.5*alpha^2*T - (2m-w)^2/(2T) }, for w<=m, m>=0; zero elsewhere`

and the marginal law of the running maximum alone follows as a corollary (Corollary 7.2.2):

`P{Mhat(T)<=m} = N((m-alpha*T)/sqrt(T)) - exp(2*alpha*m)*N((-m-alpha*T)/sqrt(T)), m>=0; the density is its derivative in m`

`[build-check]` The joint density was checked to integrate to 1 by numerical quadrature to machine precision, and its marginal was checked against the running-maximum corollary to six decimal places.

## Up-and-out barrier call

`[script]` For a call struck at `K` with an up-and-out barrier at `B > max(S(0),K)`, constant `r,sigma`, the PDE (Theorem 7.3.1):

`v_t + r*x*v_x + 0.5*sigma^2*x^2*v_xx = r*v on 0<=t<T, 0<=x<=B; v(t,0)=0; v(t,B)=0 for t<T; v(T,x)=(x-K)^+ for 0<=x<=B`

and the closed form (eq. 7.3.19/7.3.20):

`v(t,x) = x*[N(delta+(tau,x/K))-N(delta+(tau,x/B))] - exp(-r*tau)*K*[N(delta-(tau,x/K))-N(delta-(tau,x/B))] - B*(x/B)^(-2r/sigma^2)*[N(delta+(tau,B^2/(K*x)))-N(delta+(tau,B/x))] + exp(-r*tau)*K*(x/B)^(-2r/sigma^2+1)*[N(delta-(tau,B^2/(K*x)))-N(delta-(tau,B/x))], where delta_pm(tau,s) = (1/(sigma*sqrt(tau)))*[log(s)+(r +/- 0.5*sigma^2)*tau]`

The closed form is checked against that PDE residual, the boundary condition, and the large-`B` limit recovering the plain Black-Scholes price (all `[build-check]`), and separately re-derived end-to-end by `scripts/verify_closed_forms.py` together with the discrete-monitoring correction below.

The exact replicating hedge while the option remains alive is not the plain Black-Scholes delta but this barrier price function's own partial derivative: `Delta(t) = v_x(t,S(t))`, valid up to the earlier of knock-out or expiration.

Discrete monitoring matters in practice because any real implementation checks the barrier at discrete times, not continuously, which systematically overstates the true (continuously-monitored) no-touch probability and therefore overstates the option's price relative to the closed form above. The standard fix (Broadie-Glasserman-Kou) is a continuity correction that shifts the effective barrier outward:

`B_eff = B * exp( +0.5826 * sigma * sqrt(dt) )`   (for an up-barrier; the sign flips for a down-barrier)

`[script]` Re-derived directly: the uncorrected closed form, evaluated at the true barrier, is shown as a negative control to disagree with a discrete-monitoring Monte Carlo simulation by many standard errors, while the same closed form evaluated at `B_eff` agrees with the same simulation to within Monte Carlo noise. `0.5826` itself is a standard constant from the literature, not a numbered Shreve equation.

Delta-hedging a barrier option breaks down near the barrier itself (Remark 7.3.3): as the stock price approaches `B`, the option's delta can move in ways a standard hedge cannot track smoothly, because the option's value function has a kink-like sensitivity right at the barrier even though the closed form itself is continuous there. This is a qualitative, book-stated caution, not a separately numerically checked claim in this pass.

## Floating-strike lookback option

The floating-strike lookback call pays `Y(T) - S(T)`, where `Y(T) = max_{0<=u<=T} S(u)`, at expiration. Its PDE, in terms of the running maximum `y`, is (Theorem 7.4.1):

`v_t + r*x*v_x + 0.5*sigma^2*x^2*v_xx = r*v on 0<=t<T, 0<=x<=y; v(t,0,y)=exp(-r*(T-t))*y; v_y(t,y,y)=0; v(T,x,y)=y-x`

The book reduces this to a one-dimensional PDE in `(t,z)` for `z = x/y`, and the resulting closed form:

`v(t,x,y) = y*u(t,x/y); u(t,z) = (1+sigma^2/(2r))*z*N(delta+(tau,z)) + exp(-r*tau)*N(-delta-(tau,z)) - (sigma^2/(2r))*exp(-r*tau)*z^(1-2r/sigma^2)*N(-delta-(tau,1/z)) - z`

A specific point worth flagging for anyone re-deriving or re-typing this formula: at equation (7.4.34), inside this reduction's derivation, the book's printed ratio is `y/x`, not `x/y` -- confirmed correct as printed, matching the form required for the surrounding algebra to be dimensionally consistent, by two independent methods: numerical quadrature and a direct high-resolution reading of the printed page. `[book-only]`; the PDE this closed form solves was checked (see above for the general pattern), but the lookback closed form's own dimension-reduction algebra was not independently re-derived by code in this pass.

A by-product worth noting: the running minimum (or maximum) of a Brownian path has zero quadratic variation and zero cross variation with the underlying, even though it changes continuously -- `dY(t)*dY(t) = 0, dY(t)*dS(t) = 0, where Y(t) = max over [0,t] of S` -- which is part of why the dimension-reduction trick above is legitimate.

## Asian (average-price) option

An Asian call pays `( (1/T) integral_0^T S(u) du - K )^+`. Its augmented-state PDE (Theorem 7.5.1) is noted in `references/sde-pde-and-feynman-kac.md`; this file covers the replicating-portfolio, change-of-numeraire construction (Theorem 7.5.3, the Vecer method):

`gamma(t) as in (7.5.22), X(0) as in (7.5.23), X(T) = (1/c)*integral from T-c to T of S du - K; Y(t)=X(t)/S(t); g_t(t,y) + 0.5*sigma^2*(gamma(t)-y)^2*g_yy(t,y) = 0, with g(T,y)=y^+ and the two y-to-infinity limits in (7.5.41); price = S(t)*g(t,Y(t))`

which prices and hedges the Asian option by re-expressing the payoff in terms of a self-financing portfolio's wealth, switching numeraire to the stock itself partway through the argument, and solving a PDE with the wealth-to-stock ratio `y` as the state variable instead of the running average directly. `[build-check]` The self-financing wealth equation was checked by independent Euler integration, and the method's price was cross-checked by dual Monte Carlo simulation under both the risk-neutral measure and the stock-numeraire measure.

## Flagged as genuinely uncertain

- A notation-consistency correction the book makes around Theorem 7.4.1 (distinguishing two closely related symbols) was read once and not independently re-verified against the source a second time.
