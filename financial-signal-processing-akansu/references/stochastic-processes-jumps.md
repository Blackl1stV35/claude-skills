# Stochastic volatility, asymptotic expansions, and correlated Poisson processes (ch. 7, 9)

These two chapters cover different stochastic-process material -- continuous-time stochastic-volatility asymptotics in chapter 7, and discrete jump-process correlation structure in chapter 9 -- and this file treats them separately. Both build on foundations (Black-Scholes, Poisson processes) that the `stochastic-calculus-shreve` skill in this same project already covers; this file says explicitly, per topic, what is shared ground and what is genuinely additional material, rather than duplicating either chapter's full development.

## Chapter 7: stochastic volatility and asymptotic expansions (Lorig and Sircar)

### What overlaps with the `stochastic-calculus-shreve` skill (do not duplicate; cross-reference)

The `stochastic-calculus-shreve` skill's own material already covers, as setup-and-verify exercises: the Black-Scholes-Merton formula and PDE; local-volatility and Heston-type stochastic-volatility SDE systems and their governing PDEs (that skill's own notes state explicitly that a Heston closed form lies outside its chapter's scope); and Poisson-process and compensated-process foundations that this chapter's jump/Levy material builds on directly. Use `stochastic-calculus-shreve`'s `references/sde-pde-and-feynman-kac.md` and `references/jump-processes.md` for that foundational material rather than re-deriving it here.

### What is genuinely additional in this chapter

The general local-volatility (LV), stochastic-volatility (SV), and local-stochastic-volatility (LSV) SDE systems (eq. 7.1-7.2, 7.5-7.7) are the same family of models `stochastic-calculus-shreve` already sets up; this chapter's own contribution is a **general perturbation/asymptotic expansion framework** (eq. 7.8-7.12) built from a generator decomposition and a Green's-function representation, used to derive approximate closed-form option prices and implied-volatility asymptotics via Taylor-matching, for model families that do not have an exact closed form.

```
formula_notation (eq. 7.8-7.12, schematic):
(option price)  ~  sum_n  (n-th order perturbation term),  built from a generator
                    decomposition L = L_0 + epsilon*L_1 + epsilon^2*L_2 + ...
                    and a Green's-function representation of each term
```

This machinery is applied to: exponential Levy models via their Fourier/characteristic-exponent fundamental solution (eq. 7.18-7.20); the Lorig-Pagliarani-Pascucci (LPP) polynomial-coefficient expansion, with a worked Heston example (the chapter's Figure 7.2 benchmarks the expansion against the exact semi-closed-form Heston price); Lewis's small-vol-of-vol expansion; and the Fouque-Papanicolaou-Sircar-Solna (FPSS) separation-of-timescales expansion.

`[book-only]` -- the general LPP/Lewis/FPSS asymptotic expansion machinery itself, and the specific Heston benchmark comparison, are read from the text; this skill does not independently re-derive or re-benchmark the asymptotic expansions, since doing so would require reimplementing a nontrivial piece of the chapter's own derivation machinery rather than checking a single closed-form claim.

### The Merton problem with stochastic volatility

The chapter extends the classical Merton optimal-investment-consumption problem to a stochastic-volatility setting (eq. 7.27-7.29): an HJB PDE is derived for the value function, giving an optimal allocation rule `pi*` that depends on the current volatility state, with an explicit solution for CRRA (power) utility and zeroth-order and first-order approximations, `pi_0*` and `pi_1*`, derived from the same perturbation framework as the option-pricing material above.

The chapter's own claim (read from the text, not independently re-derived here) is that this zeroth-order term, `pi_0*`, equals the classical constant-volatility CRRA Merton allocation:

```
formula_notation (classical constant-volatility CRRA Merton allocation, claimed by the chapter to equal its own zeroth-order term pi_0*):
pi* = (mu - r) / (gamma * sigma^2)
```

`[script]` -- `scripts/verify_dependence_and_poisson.py`, check 5 (`check5_merton_zeroth_order`), independently confirms that this classical closed-form allocation is itself correct for the ordinary (non-stochastic-volatility) constant-volatility Merton problem. The check simulates a finite-horizon CRRA terminal-wealth problem directly (discretized wealth SDE, a fine grid search over candidate allocations using common random numbers across the grid, and a local-optimality comparison against two symmetric offset allocations), confirming the closed-form `pi*` both matches the simulation's own grid optimum (to within roughly one fine grid cell) and is a local optimum of the simulated expected utility. A mutant that uses the unrelated (`gamma=1`) mean-variance allocation `(mu-r)/sigma^2` instead of the correct, risk-aversion-adjusted allocation is confirmed to give strictly worse expected utility. This check validates only the classical constant-volatility formula itself; it does not touch chapter 7's own stochastic-volatility equations (eq. 7.27-7.29) at all, so it does not independently confirm that `pi_0*` in those equations actually reduces to this formula -- that identification remains `[book-only]`, along with the chapter's higher-order correction terms (`pi_1*` and beyond).

## Chapter 9: correlated Poisson processes (Kreinin)

### What overlaps with `stochastic-calculus-shreve` (foundation only)

`stochastic-calculus-shreve`'s `references/jump-processes.md` already covers the Poisson process, compound Poisson processes, and the compensated-Poisson martingale property as foundational material. This chapter assumes that foundation and focuses entirely on a problem that skill does not cover: how to construct and characterize the **correlation structure** between two or more Poisson processes, where no direct overlap exists and nothing here duplicates that skill's content.

### Common shock model and its structural limitation

A simple way to correlate two Poisson processes is a common-shock construction (adding a shared Poisson component to each process). This gives a correlation formula:

```
formula_notation (common shock model, CSM):
corr(N_1, N_2) = lambda_2 / sqrt( (lambda_1+lambda_2) * (lambda_2+lambda_3) )
```

which the chapter proves (its Proposition 9.3) is always non-negative -- a structural limitation of this construction, since it cannot represent negatively correlated Poisson counts at all. `[book-only]` -- this construction and its non-negativity proof are read from the text and not independently re-derived by script here.

### Backward simulation (BS) and its linear-in-time correlation

The chapter's main constructive tool is **backward simulation (BS)**, built on an order-statistic characterization of the Poisson process (its Theorem 9.1-9.2): conditional on `N_T = n` (the total count by time `T`), the sorted arrival times of a Poisson process on `[0,T]` are distributed exactly as the order statistics of `n` i.i.d. `Uniform[0,T]` draws. BS uses this fact *constructively*: first simulate the desired **terminal** joint count `(N_T^(1), N_T^(2))` with whatever dependence structure is wanted, then fill in each process's individual arrival times as i.i.d. uniform draws on `[0,T]`, sorted.

The key, and initially counterintuitive, consequence (eq. 9.17) is that the resulting correlation between the two processes' counts at an **intermediate** time `t < T` is **linear in `t`**, not constant:

```
formula_notation (eq. 9.17):
corr( N_t^(i), N_t^(j) )  =  rho_ij * (t / T)
```

This contrasts with ordinary forward simulation of correlated Poisson processes (e.g. via the common-shock model above), where the correlation of the counts is constant over time rather than growing linearly from 0 at `t=0` to the target `rho_ij` at `t=T`.

`[script]` -- `scripts/verify_dependence_and_poisson.py`, check 4 (`check4_bs_linear_in_time`), constructs a target terminal joint Poisson count via a Gaussian-copula-to-Poisson simulation, fills in arrival times via the BS recipe (i.i.d. uniform draws on `[0,T]`, sorted), and confirms the empirical correlation of the intermediate counts `(N_t^(1), N_t^(2))` matches `rho_terminal * (t/T)` (within a `4`-standard-error tolerance against Monte Carlo noise) at `t/T` in `{0.25, 0.5, 0.75, 1.0}`, where `rho_terminal` is the realized terminal-count correlation `corr(N_T^(1), N_T^(2))` -- eq. 9.17's own `rho_ij` is the correlation of the terminal counts themselves, and the Gaussian-copula construction used to build those counts does not transmit its own input correlation parameter into them exactly, so the check compares against what was actually realized rather than against the copula's input parameter. A mutant asserting the wrong claim that correlation is constant in time (i.e., equal to `rho_terminal` already at `t/T = 0.25`) is confirmed to be rejected by a large margin (observed `z` of about `91` standard errors in the reference run).

A Poisson-Wiener extension of BS (eq. 9.56-9.57) is also shown to give a linear-in-time correlation structure; `[book-only]` -- this extension is read from the text and not separately re-verified by script.

### Extreme joint distributions and the Frechet-Hoeffding bounds

Given two marginal (cumulative) distributions `P` and `Q`, the chapter characterizes the **most** and **least** correlated joint distributions consistent with those marginals, via an explicit construction (its Theorem 9.5, the "Extreme Joint Distribution," EJD):

```
formula_notation (eq. 9.29-9.30, co-monotone / maximal-correlation EJD):
p**_{i,j} = min(P_i, Q_j) - max(P_{i-1}, Q_{j-1})      (with P_{-1} = Q_{-1} = 0)
```

```
formula_notation (eq. 9.31, anti-monotone / minimal-correlation EJD):
p*_{i,j} = min(P_i, Qbar_{j-1}) - max(P_{i-1}, Qbar_j)  (with Qbar_j = 1 - Q_j, Qbar_{-1} = 1)
```

The chapter also proves (its Theorem 9.6, and Proposition 9.4 showing the two characterizations are equivalent) that this construction coincides with the classical Frechet-Hoeffding bounds:

```
formula_notation (eq. (Frechet-Hoeffding), Theorem 9.6):
H*(i,j)  = min(P_i, Q_j)
H_*(i,j) = max(0, P_i + Q_j - 1)
```

A walking algorithm (running in `O(I* + J*)`, where `I*, J*` are the supports' effective sizes) constructs the EJD efficiently without needing to enumerate the full joint support. The chapter's own numerical example (`lambda=3, mu=4` Poisson marginals) reports a maximal achievable correlation of `rho** = 0.979`.

`[script]` -- `scripts/verify_dependence_and_poisson.py`, check 3 (`check3_frechet_hoeffding`), builds the co-monotone and anti-monotone EJD constructions for two truncated Poisson marginals (`lambda=3, mu=4`, truncated at 25), confirms each sums to 1 and preserves its own marginal, and then confirms both EJD constructions are **exactly** optimal (not merely plausible) by solving a transportation linear program that directly maximizes, and separately minimizes, `E[XY]` (equivalently, correlation, since the marginals -- and hence the means and variances -- are fixed) over **all** joint distributions consistent with the two marginals. The LP solver's default feasibility tolerances leave a residual gap of around `1e-6` between the LP optimum and the closed form on this ~625-variable problem; tightening the solver's feasibility tolerances to `1e-10` shrinks that gap by roughly three orders of magnitude, confirming it is solver precision rather than a flaw in the closed-form EJD construction, and the comparison's tolerance (`1e-7`) is set accordingly, tight with respect to the tightened solve. A mutant that uses the co-monotone formula's structure without complementing `Q` (i.e., accidentally reusing the co-monotone construction where the anti-monotone one was intended) is confirmed to give a correlation far from the true minimum.

## Source and limits summary for this file

See each section's inline `[script]` / `[book-only]` tags above. The script-backed checks for this file are checks 3, 4, and 5 in `scripts/verify_dependence_and_poisson.py` (part of a combined 28-assertion run covering this file and `dependence-measures.md` together, full run roughly 15-30 seconds on the reference environment -- most of that time is check 2's and check 5's larger Monte Carlo sample sizes, needed to get a non-saturated power comparison and a well-resolved grid search respectively).
