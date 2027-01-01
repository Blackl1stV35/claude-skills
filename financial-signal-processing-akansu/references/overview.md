# Overview and scope (ch. 1)

This file summarizes the editors' framing chapter, which has no numbered formulas of its own. It exists to give the other reference files context, not as a lookup target by itself.

## What the book covers

The collection surveys how signal-processing and machine-learning tools apply to financial markets, organized loosely around three themes that this skill's own files follow: sparse/regularized portfolio construction, quantile- and CVaR-based risk methods, and stochastic-process models of prices and event arrivals.

## Terms the other files assume

- **Market risk**: the risk that a portfolio's value moves against the holder because of broad price changes, as opposed to risk specific to one issuer.
- **Sharpe ratio**: a portfolio's excess return over its volatility; used throughout the sparse-portfolio material (`sparse-regularized-portfolios.md`) as the main quality metric.
- **Alpha**: return attributable to a manager's skill rather than to market exposure.
- **Efficient market hypothesis (EMH)**: the premise that current prices already reflect available information, which motivates why finding a profitable signal at all is hard.
- **Arbitrage / statistical arbitrage**: arbitrage is a risk-free profit opportunity; statistical arbitrage relaxes this to a statistically favorable (not risk-free) bet, which is the setting for the mean-reverting portfolio material (`sparse-regularized-portfolios.md`, ch. 3).
- **Market microstructure**: the mechanics of how trades are matched and prices form at short time scales; mentioned as background, not developed with its own formulas here.
- **Sparse modeling / group sparsity**: representing a solution (portfolio weights, regression coefficients) with most entries exactly zero, or zero in predefined blocks; the organizing idea behind `sparse-regularized-portfolios.md` and part of `quantile-cvar-methods.md`.
- **cVaR** (the book's own lowercase spelling for conditional Value-at-Risk, sometimes written CVaR elsewhere in this skill to match the chapters that use that capitalization): covered in depth in `quantile-cvar-methods.md`.

## A claim to treat with caution

This overview chapter claims, in passing, that the CVaR-SVM correspondence (developed in depth later, see `quantile-cvar-methods.md`, ch. 10) gives out-of-sample generalization bounds for the resulting classifier. That specific framing appears only in this overview, not argued from first principles here; `quantile-cvar-methods.md` states the generalization-bound results directly as the source chapter develops them and should be treated as the primary reference, not this summary.

## Source and limits

`[book-only]` -- this entire file is a read-and-paraphrase of the editors' introduction; it has no numbered formulas and nothing here is independently checked by script.
