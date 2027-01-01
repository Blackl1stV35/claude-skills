# Sparse and regularized portfolio construction (ch. 2, 3, 6)

Three chapters attack a shared problem from different angles: classical mean-variance portfolio weights are unstable when the number of assets is comparable to or larger than the number of return observations, because the sample covariance matrix is then poorly conditioned or singular. Chapter 2 regularizes the Markowitz weights directly. Chapter 3 restricts attention to a specific sparse, mean-reverting basket rather than a full portfolio. Chapter 6 regularizes the covariance/precision matrix itself, one level below the portfolio weights, and uses that regularized matrix in a standard global-minimum-variance (GMV) portfolio.

## Notation collisions in this file

- **rho**: in ch. 3's SDP relaxations (below) `rho` is a sparsity-penalty weight; in ch. 3's own AR(1)/Jurek-Yang position-sizing formula, `rho` is the AR(1) mean-reversion coefficient. These are unrelated uses of the same letter within one chapter; the source text does not rename either.
- **lambda**: a ridge/Tikhonov penalty weight in ch. 2's ridge portfolio, but an eigenvalue in ch. 2's shrinkage-factor identity and in ch. 3's generalized eigenvalue problem. Context disambiguates within each formula block below.
- **tau**: a lasso penalty weight in ch. 2, unrelated to the quantile-regression `tau`/`alpha` used in `quantile-cvar-methods.md`.

## Chapter 2: sparse Markowitz portfolios (De Mol)

### Classical Markowitz and excess-return reformulation

Classical Markowitz portfolio selection solves, for a covariance matrix `C`, expected-return vector `mu`, and a target return `mu_0`:

```
formula_notation:
min_w  w' C w
s.t.   w' mu = mu_0,  w' 1 = 1
```

`[book-only]` -- this is the textbook Markowitz QP (with both a target-return constraint and a budget constraint), quoted as a reference point; it is not separately re-derived.

The chapter reframes this around excess returns over a risk-free asset (with the risk-free allocation `w0` absorbing the budget constraint, `w0 + w'*1 = 1`), which leaves a single target-excess-return constraint on the risky-asset weights `w`. Minimizing variance subject only to that target excess return `mu_0` gives the chapter's own "closed-form tangency solution" (its own name for this formula, eq. 2.5-2.7):

```
formula_notation:
w_tangency(mu_0) = (mu_0 / (mu' * C^-1 * mu)) * (C^-1 * mu)
```

`[script]` -- `scripts/verify_sparse_portfolios.py`, check 1 (`check1_ridge_tangency`), confirms this as the `lambda -> 0` limit of the ridge-regularized version below.

### Ridge (Tikhonov) regularization

Because `C^-1` is unstable in high dimensions, the chapter regularizes by adding a ridge penalty, giving a closed-form regularized tangency solution (eq. 2.10-2.12):

```
formula_notation:
w_ridge(lambda, mu_0) = (mu_0 / (mu' * (C+lambda*I)^-1 * mu)) * ((C + lambda*I)^-1 * mu)
```

`[script]` -- `scripts/verify_sparse_portfolios.py`, check 1, solves the equivalent target-return-constrained QP (`min w'Cw + lambda*w'w` s.t. `w'mu = mu_0`, with no separate budget constraint on `w`, consistent with the excess-return framing above) by SLSQP for `lambda` in `{0.5, 0.05, 1e-8}` and confirms agreement with this closed form, and confirms the `lambda -> 0` limit recovers the unregularized tangency solution above. A mutant that uses the unnormalized vector `C^-1 * mu` (skipping the target-return normalization) is confirmed to fail the portfolio's own target-return constraint, as a check that the test would actually catch that mistake.

### The ridge-inverse eigenvalue shrinkage identity

Working in the covariance matrix's own eigenbasis (eigenvalues `d_k^2`, loosely written `evals` below), the ridge inverse admits a shrinkage-factor decomposition:

```
formula_notation:
phi_lambda(d_k^2) = d_k^2 / (d_k^2 + lambda)
```

each eigenvalue of `C^-1` (not of `C` itself) is shrunk toward zero by this factor when forming `(C + lambda*I)^-1` in the eigenbasis: `C`'s own eigenvalues `d_k^2` are unchanged, but the ridge inverse's eigenvalues `phi_lambda(d_k^2) / d_k^2` are smaller than `C^-1`'s own eigenvalues `1/d_k^2` by exactly the factor `phi_lambda(d_k^2)`.

`[script]` -- `scripts/verify_sparse_portfolios.py`, check 2 (`check2_shrinkage_identity`), compares `(C + lambda*I)^-1` computed directly against the same matrix reconstructed from the eigenbasis using `phi_lambda`, to 1e-9 exactness. A mutant using the wrong factor `lambda/(evals + lambda)` (the complement of the correct shrinkage factor) is confirmed to be rejected.

### Lasso (sparse) Markowitz

The chapter adds an L1 penalty on the weights to induce sparsity. Because the standard L1-penalized QP has no closed form, the chapter solves it via a modified LARS-type path algorithm; this skill instead verifies the optimization problem's own internal consistency rather than reimplementing LARS:

```
formula_notation:
min_w  w' C w + tau * ||w||_1
s.t.   w' mu = mu_0,  w' 1 = 1
```

An equivalent reformulation splits each weight into positive and negative parts (`w = u - v`, `u,v >= 0`) so the L1 penalty becomes linear in the new variables, making the problem a QP rather than a nonsmooth problem.

`[script]` -- `scripts/verify_sparse_portfolios.py`, check 3 (`check3_lasso_markowitz`), solves the split-variable QP with SLSQP across `tau` in `{0, 1e-4, 1e-3, 5e-3, 2e-2}`, confirms the two objective forms agree, confirms the budget constraint holds, and confirms the number of effectively nonzero weights is non-increasing as `tau` grows (more penalty, no more active positions than before). It also checks that the solved optimum's objective value is at least as good as an equal-weight portfolio's, as a sanity floor.

### Other norm-family and related formulations (book-only, not separately scripted)

The chapter also discusses, without the same closed-form or script-backed treatment: a weighted-L1 variant, a general `Lp` family, a group/mixed `L1`-`L2` penalty for block sparsity, an index-tracking formulation, a rebalancing-cost penalty on `Delta-w`, and an optimal-forecast-combination formulation. `[book-only]` -- these are read from the text and are not independently re-derived. One is flagged explicitly: the forecast-combination formulation's L1 penalty cannot actually tune sparsity once the weights are already constrained to be nonnegative and sum to one, since `||w||_1` is then fixed at exactly 1 regardless of the penalty weight -- a limitation the chapter's own empirical section does not resolve.

The chapter's empirical Sharpe-ratio comparisons (Fama-French 48-industry and 100-portfolio datasets) are external data-dependent results, not re-derivable from the formulas alone, and are not reproduced by script.

## Chapter 3: mean-reverting portfolios (Cuturi and d'Aspremont)

### Predictability via generalized eigenvalues

Given the empirical lag-0 autocovariance `A_0` and, under this file's eq. 3.1 forward-lag convention (`A_k := E[x_t x_{t+k}^T]`), the lag-1 autocovariance `A_1 = E[x_t x_{t+1}^T]` of a vector process, the chapter's Box-Tiao predictability criterion reduces to a generalized eigenvalue problem:

```
formula_notation:
A_1' * A_0^-1 * A_1 * y  =  lambda * A_0 * y
```

(Book's printed display: `A_1 * A_0^-1 * A_1' * y = lambda * A_0 * y`, the opposite transpose placement; see the note below for why this file uses the form above instead.)

solved in the book via a reduction through `A_0^{-1/2}` to an ordinary symmetric eigenvalue problem.

**A note on transpose placement.** The book's own printed page (pp. 26-27) states, in the course of deriving this result: eq. 3.1's `A_1 = E[x_t x_{t+1}^T]`; then `A_1 = A_0 * H1` (no transpose on `H1`, where `H1` is the Yule-Walker coefficient matrix with `x_t ~= H1 * x_{t-1}`); then `H1 = A_0^-1 * A_1`; then that the predictable covariance `H1 * A_0 * H1'` equals `A_1 * A_0^-1 * A_1'` (`A_1` untransposed on the left). These cannot all hold together: substituting the VAR(1) recursion into eq. 3.1's own `A_1` gives `A_1 = A_0 * H1'` (transposed), not `A_0 * H1` as printed, so the chain is internally inconsistent as written, and the page does not say which step is the slip. The ground-truth check below settles which placement is correct for eq. 3.1's `A_1`. With eq. 3.1's `A_1` (the convention this file's scripts estimate throughout), the independent ground-truth check confirms `A_1' * A_0^-1 * A_1` (this file's formula above) against a predictable covariance computed only from the known VAR(1) coefficients, and confirms that the book's literal `A_1 * A_0^-1 * A_1'`, built from that same eq.-3.1 `A_1`, does not match that ground truth. (`A_1 * A_0^-1 * A_1'` is the correct form for the opposite convention, `A_1 := E[x_{t+1} x_t^T]` -- but that convention is not what eq. 3.1 defines, so this file does not use it.) The same `A_1 * A_0^-1 * A_1'` matrix also appears in the eigenvector-reconstruction formula on p.27 and as `M` in program (P1) on p.29; both inherit the same issue and should likewise be read as `A_1' * A_0^-1 * A_1` when `A_1` is eq. 3.1's forward-lag autocovariance.

`[script]` -- `scripts/verify_sparse_portfolios.py`, check 4 (`check4_predictability`), simulates a VAR(1) process, estimates `A_0, A_1` via Yule-Walker, and compares the direct generalized eigensolve (`scipy.linalg.eigh(Ahat0, A0)`-style call) against the book's own `A_0^{-1/2}`-route reconstruction. It also checks the transpose placement itself directly against ground truth: the true predictability ratio, computed only from the known VAR(1) coefficient matrix and innovation covariance via the discrete Lyapunov equation (never from the sample `A_0`/`A_1` used to build the matrix under test), must match `A_1' * A_0^-1 * A_1` computed from many independent replicate simulations to within sampling noise, and must clearly disagree with the transposition-swapped form `A_1 * A_0^-1 * A_1'` built from that same (forward-lag) `A_1`. A mutant using the portfolio corresponding to the largest (rather than smallest, most-predictable) eigenvalue is confirmed to be rejected.

### Portmanteau and crossing statistics

The chapter gives two further quantitative measures of mean-reversion: a portmanteau (Box-Pierce-style) statistic built from the sample autocovariances, and a crossing-rate statistic. For an AR(1) process with coefficient `rho`, the chapter's own closed form for the expected zero-crossing rate is a cosine link:

```
formula_notation:
(expected crossing rate) = arccos(rho) / pi
```

`[script]` -- `scripts/verify_sparse_portfolios.py`, check 5 (`check5_crossing_statistic`), simulates AR(1) paths at `rho` in `{-0.5, 0, 0.3, 0.7, 0.9}` (`T=400`, 20,000 paths, **initialized from the AR(1) process's own stationary distribution**, which matters because a non-stationary start biases the measured crossing rate at high `rho`: the process's long relaxation time there leaves a detectable transient bias within the simulated horizon, which drawing the initial state from the stationary law removes) and compares the empirical crossing rate against the closed form. A mutant using the superficially similar but wrong formula `arccos(rho)/(2*pi)` is confirmed to be rejected.

### Sparse, variance-floored, cardinality-constrained basket selection

The chapter poses the basket-selection problem as a nonconvex optimization with a variance floor `nu` and a cardinality constraint `k` limiting how many assets the basket may hold, then relaxes it to a semidefinite program (SDP) by lifting to a rank-one matrix `Y = y*y'` and relaxing the rank constraint, with an L1 penalty (weight `rho`) on `Y` to encourage the relaxed solution back toward sparsity/low rank. `[book-only]` -- the SDP relaxations themselves, and the chapter's own tightness result (credited to Brickman and to Barvinok, and explicitly called "mostly anecdotal" by the chapter) showing the relaxation is exact only in the special case with no mean term, no cardinality constraint, and no L1 penalty, are read from the text and not independently re-derived here; solving the SDPs themselves is out of scope for this skill's verification scripts. One of the SDP relaxations' constraints uses a symbol `B` that is not defined elsewhere in the chapter and is most likely intended to be `A_0`; this is flagged as unresolved rather than silently assumed.

### Position sizing for a mean-reverting basket (Jurek-Yang)

Once a mean-reverting basket is constructed, the chapter gives a continuous-time optimal position-sizing rule (crediting Jurek and Yang) for an AR(1)-like mean-reverting process with level `x_t`, long-run mean `mu`, mean-reversion coefficient `rho`, diffusion coefficient `sigma`, and current wealth `W_t`:

```
formula_notation:
N_t = (rho * (mu - x_t) / sigma^2) * W_t
```

`[book-only]` -- read from the text; this position-sizing rule is not separately re-derived by script in this skill (it depends on a continuous-time optimal-control argument outside the scope of the sparse-portfolio verification script).

The chapter's empirical section (210 implied-volatility series, 2004-2010) is external data and is not re-derivable from the formulas alone.

## Chapter 6: high-dimensional covariance and precision estimation (Fan, Liao, and Liu)

### Approximate factor model and conditional sparsity

The chapter models returns via an approximate factor structure and assumes the *residual* covariance (after removing common factors) is sparse, even though the raw covariance is not:

```
formula_notation:
Y_t = B * f_t + u_t,   Cov(u_t) = Sigma_u  (assumed sparse / conditionally sparse)
```

### Known-factor thresholded covariance estimator and the Sherman-Morrison-Woodbury identity

When the factors are observed, the chapter estimates the residual covariance by thresholding the sample residual covariance, then reconstructs the full covariance estimate and inverts it using the Sherman-Morrison-Woodbury identity rather than a direct, unstable inversion:

```
formula_notation:
(B*Sigma_f*B' + Sigma_u)^-1  =  Sigma_u^-1 - Sigma_u^-1*B*(Sigma_f^-1 + B'*Sigma_u^-1*B)^-1*B'*Sigma_u^-1
```

`[script]` -- `scripts/verify_sparse_portfolios.py`, check 6 (`check6_smw_identity`), confirms this identity to 1e-6 exactness on a `N=40, K=3` factor-model example, comparing the direct inverse to the right-hand side. A mutant that flips the minus sign (using `+` in place of `-`) is confirmed to be rejected.

### POET: optimization-free factor-based covariance estimation

POET (Principal Orthogonal complEment Thresholding) estimates the covariance without needing the factors to be observed: it uses the leading eigenvalues/eigenvectors of the sample covariance as implied factor loadings, thresholds the remaining (orthogonal-complement) part, and reconstructs the estimate from there, combined with a Bai-Ng-type criterion for choosing the number of factors. `[book-only]` -- POET's construction and its minimax convergence-rate results are read from the text; this skill's script checks the underlying factor-model/SMW identity (above) rather than reimplementing POET's thresholding and factor-count selection end to end.

### Column-by-column Gaussian precision estimation

A separate route to a sparse precision matrix (inverse covariance) exploits a Gaussian-graphical-model identity: regressing one variable `Y_j` on all the others `Y_{\j}` gives

```
formula_notation:
Omega_jj = 1 / sigma_j^2
Omega_{\j, j} = - sigma_j^-2 * beta_j
```

where `sigma_j^2` is the residual variance and `beta_j` is the regression-coefficient vector from regressing `Y_j` on `Y_{\j}`. This identity is the basis for several related precision-matrix estimators the chapter surveys (neighborhood pursuit, Dantzig selector, CLIME, SCIO, scaled lasso, and the chapter's own TIGER algorithm, which uses a square-root-lasso column regression and is described as "tuning-insensitive" relative to the others). `[book-only]` -- TIGER's own algorithmic steps and its stated minimax convergence rate are read from the text; only the underlying column-regression identity is independently checked here.

`[script]` -- `scripts/verify_sparse_portfolios.py`, check 7 (`check7_column_precision`), builds a tridiagonal (sparse) true precision matrix (`p=6`), and for column `j=2`, runs 40 Monte Carlo repetitions of an `n=30,000`-sample OLS regression recovery of `Omega_jj` and a genuine nonzero neighbor's off-diagonal entry `Omega_{j-1,j}`. A mutant that drops the minus sign in the off-diagonal formula is checked against a genuinely nonzero true neighbor value (not a coordinate that happens to be zero in the true matrix, which would make the sign flip undetectable by construction) and is confirmed to be rejected.

### Global minimum-variance portfolio from the regularized covariance

Once a (regularized or factor-based) covariance estimate `Sigma` is in hand, the chapter applies it in the standard closed-form global-minimum-variance (GMV) portfolio:

```
formula_notation:
w_GMV = (Sigma^-1 * 1) / (1' * Sigma^-1 * 1)
```

`[script]` -- `scripts/verify_sparse_portfolios.py`, check 8 (`check8_gmv`), confirms this closed form against an SLSQP QP solve (`N=10`) and confirms a mutant using the unnormalized vector `Sigma^-1 @ 1` fails the portfolio's budget constraint.

### Factor-pricing and power-enhancement tests (book-only)

The chapter also covers a factor-pricing test and a power-enhancement test (PEM) that combines a Wald-type statistic with a sparse-alternative screening statistic to detect small, sparse pricing anomalies that a pure Wald test would miss, plus an efficient weighted-PCA estimator that reweights observations by `Sigma_u^-1`. `[book-only]` -- these are read from the text; the chapter's own crisis-period empirical application (S&P 500 TIGER network estimation, and a PEM study spanning 1980-2012) is external data and is not re-derivable.

## Relationship to the `prado-afml-modelling` skill

Both chapter 6 (here) and that skill's Hierarchical Risk Parity (HRP) material target the same underlying problem -- a sample covariance/correlation matrix that becomes numerically unreliable as the number of assets grows relative to the sample size -- but answer it in opposite ways: this chapter's methods (POET, TIGER, CLIME, factor models) regularize the matrix and still invert it; HRP avoids inverting the covariance matrix altogether by using a hierarchical clustering-based allocation instead. These are complementary remedies for the same diagnosis, not the same method, and are not merged into one treatment here.

Chapter 2's lasso/ridge Markowitz weights and HRP are likewise a different method family solving the same diagnosed instability in portfolio weights, not a redundant pair.

## Source and limits summary for this file

See each section's inline `[script]` / `[book-only]` tags above. The script-backed checks are all in `scripts/verify_sparse_portfolios.py` (8 check functions, 48 individual assertions including negative controls, full run in under 15 seconds on the reference environment). Everything tagged `[book-only]` above was read carefully from the chapter text but has no independent numerical or symbolic re-derivation in this skill.
