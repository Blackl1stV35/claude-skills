# Statistical dependence measures (ch. 8, Matteson, James, and Nicholson)

This chapter surveys ways to measure and test dependence between financial time series beyond ordinary Pearson correlation, which is a poor summary of dependence for the heavy-tailed, nonlinear dependence structures common in financial returns.

## Correlation measures

- **Pearson correlation**, with the standard Fisher z-transform for inference.
- **Huber-type robust correlation**, a down-weighted version of Pearson correlation intended to resist outliers.
- **Kendall's tau**, a rank-based concordance measure, and its autocorrelation-function analogue for a single series:

```
formula_notation (eq. 8.1-8.2):
tau_hat = (concordant pairs - discordant pairs) / (concordant pairs + discordant pairs)
```

- **Spearman's rho**, another rank-based measure, covered alongside Kendall's tau.

`[script]` -- `scripts/verify_dependence_and_poisson.py`, check 2 (`check2_kendall_vs_pearson_power`), reproduces the chapter's qualitative claim (its section 8.2.1) that Kendall's tau-based dependence tests retain statistical power under heavy-tailed innovations at least as well as Pearson-correlation-based tests. The sample size per test (`n=50`) and true correlation (`0.3`) are chosen deliberately so that neither test's power saturates near 1.0 -- a saturated comparison, with both tests near-certain to reject, cannot show a power difference in either direction, which would let this check pass regardless of whether the underlying claim is true. Across 2,000 simulated sample pairs per distribution, under genuinely Gaussian innovations Pearson's test power is not below Kendall's by a meaningful margin (Pearson is the more efficient test under normality), while under heavy-tailed innovations (Student-t, df=2.5, constructed via a Gaussian copula so both cases share the same underlying dependence structure) Kendall's test power exceeds Pearson's by a standard-error-significant margin.

## Model misspecification tests (book-only)

The chapter covers several classical and GARCH-family misspecification tests -- Ljung-Box, Box-Pierce, McLeod-Li, the Engle Lagrange-multiplier test for ARCH effects -- and multivariate volatility models (VAR/VECH-GARCH, BEKK-GARCH). `[book-only]` -- these are read from the text and not independently re-derived here.

## Granger causality, linear and nonlinear

The chapter covers the standard linear Granger-causality test, then a nonlinear test due to Diks and Panchenko, presented as a correction to an earlier nonlinear test (Hiemstra-Jones) that is known to be biased specifically when the series under test have independent ARCH effects -- a common feature of financial return series, which is why the chapter recommends the Diks-Panchenko statistic over the older test in this setting. `[book-only]` -- the exact statistic and its bias-correction argument are read carefully from the chapter and not independently re-derived by script here.

## Copulas

The chapter introduces Sklar's theorem (its Definition 8.14 and Theorem 8.1) as the foundation for copula modeling, the inference-functions-for-margins (IFM) fitting method, and the Archimedean copula family (Clayton, AMH, Joe, Frank, Gumbel).

### Gaussian-copula Kendall's-tau mapping

For a Gaussian copula with correlation parameter `Omega`, there is a closed-form link between `Omega` and the population Kendall's tau:

```
formula_notation (eq. 8.13):
Omega_{ij} = sin( (pi/2) * tau_hat )
```

`[script]` -- `scripts/verify_dependence_and_poisson.py`, check 1 (`check1_gaussian_copula_tau`), simulates bivariate Gaussian data at `omega` in `{-0.6, -0.2, 0.3, 0.7, 0.9}` (n=80,000), estimates Kendall's tau from the simulated data, and confirms `sin(pi/2 * tau_hat)` recovers the true `omega` to within `0.02`. A mutant that uses `tau_hat` directly as the correlation estimate, skipping the sine transform, is confirmed to be rejected at every tested `omega` (with a margin that widens as `|omega|` grows, since the untransformed and correctly-transformed values are closest together near `omega=0`).

### Tail dependence

```
formula_notation (eq. 8.16-8.18, upper tail dependence):
u(p) = ( 1 - 2*p + C(p,p) ) / (1 - p)
```

`[book-only]` -- this form has been confirmed by a careful reading of the chapter's own formula, but it is not separately re-derived by Monte Carlo simulation in this skill's scripts.

## Source and limits summary for this file

See each section's inline `[script]` / `[book-only]` tags above. The script-backed checks for this file are checks 1 and 2 in `scripts/verify_dependence_and_poisson.py` (part of a combined 28-assertion run covering this file and `stochastic-processes-jumps.md` together, full run roughly 15-30 seconds on the reference environment -- most of that time is check 2's and check 5's larger Monte Carlo sample sizes, needed to get a non-saturated power comparison and a well-resolved grid search respectively).
