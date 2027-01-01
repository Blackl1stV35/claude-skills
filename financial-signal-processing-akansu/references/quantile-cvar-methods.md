# Quantile regression, CVaR, and related loss functions (ch. 4, 10, 11)

Three chapters share one underlying idea -- a piecewise-linear "check function" loss whose kink sits at a chosen quantile -- but each chapter names its own parameter differently and, in one case, uses the opposite sign convention from the others. This file leads with an explicit translation table before giving any formulas, because presenting these chapters' equations as literally interchangeable would be wrong.

## Notation translation table (read this before comparing formulas across chapters)

| Chapter | Parameter name | Convention | Residual/loss sign |
|---|---|---|---|
| ch. 4 (Kambadur, Lozano, Luss) | `tau` in (0,1) | weights the **non-negative** part of the residual by `(1 - tau)` and the **negative** part by `tau` | see `ch4_check_function` below |
| ch. 10 / ch. 11 (Gotoh-Takeda; Uryasev) | `alpha` in (0,1) | Koenker-Bassett convention: weights the **non-negative** part by `alpha` and the **negative** part by `(1 - alpha)` | see `ch11_check_function` below |

These two conventions are **mirror images** of each other, not independently chosen parameterizations of the same quantity: the two check functions agree exactly when `alpha = 1 - tau` (equivalently `tau = 1 - alpha`), not when `alpha = tau`. They are never "the same formula" without that relabeling.

```
formula_notation (ch. 4, eq. 4.3):
c_tau(r) = sum_i ( -tau + 1{r_i >= 0} ) * r_i
```

```
formula_notation (ch. 10 / ch. 11, Koenker-Bassett check function):
c_alpha(z) = alpha * z_+  +  (1 - alpha) * z_-
           where z_+ = max(z,0), z_- = max(-z,0)
```

`[script]` -- `scripts/verify_quantile_cvar.py`, check 5 (`check5_notation_translation`), confirms these two check functions agree exactly under the relabeling `alpha = 1 - tau` across `tau` in `{0.1, 0.3, 0.5, 0.7, 0.9}`, and confirms a mutant that uses `alpha = tau` directly (no relabeling) is rejected at every `tau` except the symmetric fixed point `tau = 0.5` (where `1 - tau = tau`, so the "mutant" and the correct relabeling are forced to coincide -- this one coincidence is excluded from the mutant sub-check rather than mislabeled as a failure).

A second cross-chapter translation, between ch. 10's CVaR risk measure and ch. 11's CVaR-*deviation* measure, needs **both** a parameter flip and a sign flip, not just one or the other -- see "CVaR-deviation vs CVaR" below.

## Chapter 4: temporal causal modeling via check-function and group-sparse regression (Kambadur, Lozano, Luss)

### Granger-causality regression and check-function quantile loss

The chapter's baseline is an ordinary Granger-causality F-test regression (eq. 4.1-4.2), extended with lasso, adaptive-lasso, and group-lasso penalized estimators to select which lagged variables Granger-cause a target series. It then introduces a quantile-regression loss (eq. 4.3, quoted above as `c_tau`) to model causality in the tails of the distribution rather than only in the conditional mean, optimized via a greedy **group orthogonal matching pursuit (OMP)** algorithm (the chapter's Figure 4.3 gives the full pseudocode: at each step, add the group of variables whose inclusion most reduces the residual sum of squares, until a stopping criterion is met) and a **quantile group OMP** variant (Figure 4.5) that substitutes the check-function loss for squared-error loss in the same greedy scheme.

`[book-only]` -- the group-OMP greedy algorithms themselves are read from the text; this skill's script checks the check-function loss's algebraic relationship to ch. 10/11's convention (see the translation table above) rather than reimplementing the greedy selection procedure.

### Markov-switching VAR and the Bayesian hierarchical group-lasso extension

The chapter also models regime changes via a Markov-switching VAR (eq. 4.4) and gives a Bayesian hierarchical group-lasso prior with a MAP/EM reweighted update (eq. 4.5) -- an EM algorithm whose E-step uses a forward-backward recursion and whose M-step refits a group-lasso regression, with BIC used to select the number of hidden states. `[book-only]`, and specifically lower-confidence than the rest of this file: the exact equation layout for eq. 4.5 is less certain than the other formulas quoted here, so it is noted as lower-confidence rather than presented on equal footing.

### Empirical material (not re-derivable)

The chapter's worked example (an iShares ETF panel: 15 countries plus gold and oil, 2005-2015) and its synthetic-data recovery experiments (measuring F1 score and a Rand-index-style clustering-accuracy statistic) are external/simulation-specific results. The recovery-accuracy *method* (comparing estimated support/cluster structure against a known ground truth) is reproducible in principle, but the specific reported numbers are not re-derived here. One inconsistency is flagged rather than resolved: the chapter's own description of its Rand-index-like statistic as "higher is more accurate" is not obviously consistent with the standard Rand-index definition it appears to be based on (which would usually need `1 - R`, not `R`, to read that way); this is noted as unresolved, not corrected.

## Chapter 10: CVaR minimization and its equivalence to SVM formulations (Gotoh and Takeda)

### VaR and CVaR definitions

For a loss random variable `L` and confidence level `alpha` in (0,1):

```
formula_notation (Def. 10.1-10.2, eq. 10.1):
VaR_alpha(L) = inf{ c : P(L <= c) >= alpha }
CVaR_(alpha,P)[L] = inf_c { c + (1/(1-alpha)) * E[ max(L - c, 0) ] }
```

A closed form exists when `L` is normally distributed (eq. 10.4); `[script]` -- `scripts/verify_quantile_cvar.py`, check 1e, confirms a fine quantile-discretized normal-distribution CVaR matches this closed form.

### Finite-scenario CVaR: primal LP, dual LP, and a greedy closed form

For a finite set of scenarios with losses sorted from worst to best, `L_(1) >= L_(2) >= ... >= L_(m)`, and probabilities `p_(i)` attached to each sorted position, the chapter gives three equivalent ways to compute CVaR at level `alpha` (Example 10.2, eq. 10.5-10.7):

```
formula_notation (eq. 10.5, primal LP):
min_{c,z}  c + (1/(1-alpha)) * sum_i p_i * z_i
s.t.       z_i >= L_i - c,   z_i >= 0   for all i
```

```
formula_notation (eq. 10.6, dual LP): the corresponding LP dual, not separately restated here
```

```
formula_notation (eq. 10.7, greedy closed form):
CVaR = (1/(1-alpha)) * sum_{i <= k} p_(i) * L_(i)
       +  ( 1 - (1/(1-alpha)) * sum_{i <= k} p_(i) ) * L_(k+1)
```

where `k` is the largest index such that `sum_{i<=k} p_(i) <= 1 - alpha`. **The `1/(1-alpha)` factor applies only to the first sum term, not to the whole second term.** A misplaced-bracket version of this formula, with the closing bracket one term too far to the right, fails a simple sanity check with uniform probabilities, `m=10`, `alpha=0.8`: the correct weights on the `k+1`-th and surrounding terms sum to 1 exactly, while the misplaced-bracket version sums to `1/(1-alpha) = 5`.

`[script]` -- `scripts/verify_quantile_cvar.py`, check 1 (`check1_cvar`), confirms the greedy closed form agrees with a direct LP solve of eq. 10.5 (via `scipy.optimize.linprog`) across `alpha` in `{0.5, 0.75, 0.9, 0.95}` on random scenario sets, confirms the greedy weights sum to 1 (eq. 10.7's own internal consistency), and confirms a mutant using the misplaced-bracket formula is rejected at every tested `alpha`.

### CVaR's dual representation and the SVM family

The chapter develops CVaR's dual/risk-envelope representation (eq. 10.9-10.11) and a family of support-vector formulations: hard/soft-margin SVM, `nu`-SVC, extended-`nu`-SVC, one-class SVM, support vector data description (SVDD), and `nu`-SVR (eq. 10.13-10.21). `[book-only]` for the SVM formulations' own derivations; the chapter's headline equivalence result is checked directly (next).

### The central equivalence: nu-SVC is a CVaR minimization

For a margin-based classifier with weights `w`, bias `b`, labels `Y`, and features `X`, the chapter's key result (eq. 10.22) is:

```
formula_notation (eq. 10.22):
nu-SVC objective  =  (1/2)*||w||^2  +  C * CVaR_(1-nu, 1_m/m)[ -Y*(X*w - 1_m*b) ]
                     with C = nu
```

This equivalence holds specifically because the margin loss `-Y*(Xw-b)` used here is positively homogeneous in `(w,b)`; the chapter notes this fails for ordinary C-SVC's hinge loss, which is not positively homogeneous in the same way, so the equivalence does not carry over to plain C-SVC. Related equivalences (extended-`nu`-SVC and one-class SVM as CVaR minimizations, eq. 10.26-10.28) follow the same pattern.

`[script]` -- `scripts/verify_quantile_cvar.py`, check 6 (`check6_nu_svc_cvar`), solves both the `nu`-SVC form (eq. 10.16) and the CVaR-minimization form (eq. 10.22) via direct nonlinear minimization on a small synthetic 2D classification problem (`m=40`, `nu=0.3`) and confirms the two resulting decision boundaries classify grid points identically (matching on both a held-out grid and the training points).

### Generalization bounds and robust-optimization extensions (book-only)

The chapter states generalization bounds for the nu-SVC/CVaR classifier (Theorem 10.4-10.5) and several distributionally- and measurement-wise-robust optimization variants (Examples 10.5-10.7, all three of which are quadratically-constrained QPs, not LPs, despite a superficial resemblance to the LP material above; a measurement-wise-robust formulation, Proposition 10.3, recovers the elastic net as a special case). A CVaR-regression template (eq. 10.29-10.32) is shown to recover ordinary least squares, ridge, lasso, quantile regression, `nu`-SVR, and SVDD as special cases. `[book-only]` -- none of this is independently re-derived by script here; the chapter's own footnote forward-references ch. 11 for "ridge regression and lasso," but ch. 11 covers a sparse-reconstruction (SPARCO/lasso-type) example without a section literally titled "ridge regression" -- this forward reference is only partially matched by the material actually present in ch. 11.

## Chapter 11: regression models and error/deviation measures in risk management (Uryasev)

### The RUZ (Rockafellar-Uryasev-Zabarankin) axiomatic framework

The chapter builds a general axiomatic theory of error measures (properties E1-E4) and deviation measures (properties D1-D4), with a deviation-via-projection construction:

```
formula_notation (eq. 11.3-11.8):
D(X) = inf_c E(X - c)           (deviation, via optimal projection onto a constant)
S(X) = argmin_c E(X - c)        (the associated "statistic" -- the optimal projection point)
```

Specializing the error measure `E` recovers familiar pairs: squared-error gives (deviation = variance, statistic = mean); absolute error gives (deviation = MAD, statistic = median); and an asymmetric mean-absolute-error gives (deviation = CVaR-deviation, statistic = a quantile) -- this last row is the one developed in depth through the rest of the chapter.

### CVaR-deviation

```
formula_notation (eq. 11.8):
CVaR^Delta_alpha(X) = E[X] - (1/alpha) * integral_0^alpha q_X^+(s) ds
```

where `q_X^+` is the upper quantile function of `X`.

### CVaR-deviation vs ch. 10's CVaR: the exact cross-chapter translation

CVaR-deviation (this chapter, applied to a *return* or *outcome* `X`) and CVaR (ch. 10, applied to a *loss* `L`) are related, but the relationship needs **two** substitutions together, not one:

```
formula_notation (cross-chapter translation):
CVaR^Delta_alpha(X)  =  CVaR_{1-alpha}(L = -X)  -  E[L]
```

Both a parameter flip (`alpha` in this chapter's convention corresponds to `1 - alpha` in ch. 10's convention) and a sign flip (`X` here corresponds to `-L`, i.e. outcome-to-be-maximized vs. loss-to-be-minimized) are needed simultaneously. Describing this as simply "CVaR minus the mean" under one shared convention, without both substitutions, is not correct.

`[script]` -- `scripts/verify_quantile_cvar.py`, check 4 (`check4_cvar_deviation_translation`), confirms this exact identity numerically across `alpha` in `{0.05, 0.1, 0.2}`.

### Mixed quantile/CVaR deviation

```
formula_notation (eq. 11.9-11.11):
(mixed CVaR-deviation) = sum_k lambda_k * CVaR^Delta_{alpha_k}(X)
```

where the thresholds `alpha_k` (not the weights `lambda_k`) lie in `(0,1)` -- an important distinction, since a superficially similar-looking formula could mistakenly constrain the weights to `(0,1)` instead.

### Error decomposition, least squares, and median regression

The chapter's error-decomposition theorem (eq. 11.18-11.21) is the structural result underlying the rest of the chapter's regression material; least-squares regression (eq. 11.22-11.27) and median regression (eq. 11.28-11.32) are developed as special cases, alongside a sparse-reconstruction formulation drawing on the SPARCO toolbox (eq. 11.33-11.36). `[book-only]` for the decomposition theorem and these specific cases; the chapter's next two formulations (quantile regression and mixed quantile regression) are the ones independently checked by script.

### Quantile regression: check-function form and its LP

```
formula_notation (eq. 11.37, unconstrained check-function form):
min  E[ alpha * Z_+  +  (1-alpha) * Z_- ],   Z = Y - c0 - sum_k c_k * X_k
```

```
formula_notation (eq. 11.39, finite-scenario LP):
min_{c0,c,zeta}  sum_j p_j * ( y_j - c0 + alpha^-1 * zeta_j - sum_k c_k * x_kj )
s.t.             zeta_j >= c0 + sum_k c_k * x_kj - y_j,   zeta_j >= 0
```

`[script]` -- `scripts/verify_quantile_cvar.py`, check 2 (`check2_quantile_regression`), solves both forms (direct nonlinear minimization of eq. 11.37 vs. `linprog` on eq. 11.39) across `alpha` in `{0.25, 0.5, 0.75, 0.9}`, confirms both recover the same intercept and slope, and confirms an exact algebraic identity derived for this check -- that `alpha` times the LP's objective value equals the `p`-weighted mean check-function loss (eq. 11.37), evaluated at the LP's own optimal parameters -- holds to numerical precision (`1e-6`). This identity (not a naive equality of the two objectives' raw values, which differ by exactly this `1/alpha` scale factor and by the LP's weighting convention) is what eq. 11.39 actually claims.

### Mixed quantile regression

```
formula_notation (eq. 11.42):
min  E[Y - sum_j c_j*X_j]
     + sum_k lambda_k * ( (1/alpha_k) * E[ max(0, C_k - sum_j c_j*X_j) ]  -  C_k )
intercept: c0 = sum_k lambda_k * C_k
```

**Only the expectation term is scaled by `1/alpha_k`; the trailing `- C_k` is not inside that scaling.** A misgrouped version of this formula, with the whole `(... - C_k)` bracket scaled by `lambda_k/alpha_k`, does not satisfy the check in this file's companion script (below); the form shown here does.

`[script]` -- `scripts/verify_quantile_cvar.py`, check 3 (`check3_mixed_quantile`), confirms the jointly-optimized `C_k` values equal the `alpha_k`-quantiles of the fitted residual (the statistic eq. 11.38 associates with this deviation measure) for `alpha_k` in `{0.1, 0.5, 0.9}`, confirms the objective above is no worse than a deliberately bad reference point, and confirms a mutant using the misgrouped-bracket formula is rejected when evaluated at the correct optimum.

### Robust regression and named applications (book-only)

The chapter also covers nonconvex robust-regression variants (least median of squares, least trimmed squares, and a two-tailed VaR-deviation regression, eq. 11.47-11.52) and names several applications -- index tracking, CDO hedging, radiation-therapy treatment planning, mortgage-pipeline hedging, and investment-style classification. `[book-only]` -- the nonconvex formulations and the named applications are read from the text only.

## Source and limits summary for this file

See each section's inline `[script]` / `[book-only]` tags above. The script-backed checks are all in `scripts/verify_quantile_cvar.py` (6 check functions, 42 individual assertions including negative controls and the cross-chapter notation-translation check, full run under 1 second on the reference environment).
