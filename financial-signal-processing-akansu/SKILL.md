---
name: financial-signal-processing-akansu
description: Use this skill for questions about sparse/regularized portfolio construction, mean-reverting basket selection, high-dimensional covariance/precision estimation, quantile regression and CVaR-based risk measures, the CVaR-SVM equivalence, AR(1)-based eigenportfolio construction, statistical dependence measures (Kendall's tau, copulas, tail dependence), correlated Poisson-process modeling, and stochastic-volatility option-pricing asymptotics. Triggers on questions about why a sparse-portfolio or CVaR formula holds, what a book chapter's notation means relative to another chapter's, whether a proposed closed form is correctly stated, or how to numerically check one of these methods. Distilled from "Financial Signal Processing and Machine Learning" (Akansu, Kulkarni, and Malioutov, eds., Wiley-IEEE Press, 2016), in the skill's own words, with four companion scripts that independently re-derive the book's core numerical claims.
---

# Financial signal processing and machine learning (Akansu, Kulkarni, Malioutov, eds.)

This skill is a decision aid for the signal-processing and machine-learning methods this book collects. It does not predict markets and is not investment advice; it answers "does this formula hold together, what does this chapter's notation mean relative to that one, and how confident should I be in it" questions, pointing at the right closed form, the conditions it needs, and a tiered confidence rating.

Work top-down:

1. Identify the question's topic and open the matching file under `references/` using the "Need / file" table below.
2. Before using any formula, check its confidence tag in that file's own text: `[script]` or `[book-only]`. A `[book-only]` formula should be treated as "carefully transcribed from the book," not as "independently tested."
3. If the topic involves more than one chapter's notation (quantile/CVaR methods especially), read the relevant notation-translation table in `references/quantile-cvar-methods.md` **before** treating two chapters' formulas as interchangeable. They frequently are not, without an explicit relabeling.
4. For every `[script]`-tagged claim, the matching script under `scripts/` is a runnable, reproducible check. Read its header before trusting a number from it; each script states its own tolerance policy and seeds.
5. Every formula in `references/` is quoted in its own `formula_notation` block, matching the source chapter's own notation (not retyped into a single house style across chapters) -- because, as the notation-collision notes below and in `references/sparse-regularized-portfolios.md` and `references/quantile-cvar-methods.md` show, the book itself is not notationally uniform across chapters.

## Shared notation and known collisions

| Symbol | Default meaning | Known collision |
|---|---|---|
| `rho` | AR(1)/correlation coefficient (ch. 3, 5, 9) | In ch. 3, also reused as an unrelated sparsity-penalty weight in the SDP relaxations -- see `references/sparse-regularized-portfolios.md` |
| `lambda` | Eigenvalue (ch. 2 shrinkage identity, ch. 3, ch. 5) | In ch. 2's ridge portfolio, a penalty weight instead; in ch. 11's mixed quantile regression, a deviation-measure weight instead -- context disambiguates per formula |
| `tau` | Lasso penalty weight (ch. 2) | In ch. 4, a quantile-regression parameter with the **opposite** sign convention from ch. 10/11's `alpha` -- see the explicit translation table in `references/quantile-cvar-methods.md`, do not treat `tau` and `alpha` as the same parameter |
| `alpha` | CVaR/quantile confidence level (ch. 10, 11); EJD probability index (ch. 9, unrelated use) | Ch. 11's CVaR-**deviation** convention and ch. 10's CVaR convention need both a parameter flip (`alpha` vs `1-alpha`) and a sign flip (outcome vs loss) to translate between them -- see `references/quantile-cvar-methods.md` |
| `omega` | Root of the AR(1) KLT transcendental equation (ch. 5) | Also used as a Gaussian-copula correlation parameter in ch. 8 -- unrelated use, context disambiguates |
| `B` | Undefined in one of ch. 3's SDP relaxation constraints | Flagged as an unresolved likely-typo for `A_0` in `references/sparse-regularized-portfolios.md`; not silently assumed |
| `A_1` (ch. 3 Box-Tiao derivation) | Printed chain (`A_1 = A_0*H1`, `H1 = A_0^-1*A_1`, `H1*A_0*H1' = A_1*A_0^-1*A_1'`) does not close algebraically with eq. 3.1's own `A_1` definition | Flagged and checked against a VAR(1) ground truth in `references/sparse-regularized-portfolios.md`; this skill uses `A_1'*A_0^-1*A_1` throughout, not the book's literal `A_1*A_0^-1*A_1'` |

## Need / file

| Need | File |
|---|---|
| Book scope, survey terminology (Sharpe, alpha, EMH, arbitrage, microstructure, sparse/group sparsity) | `references/overview.md` |
| Sparse/ridge/lasso Markowitz portfolios, mean-reverting basket selection and position sizing, high-dimensional covariance/precision estimation (POET, TIGER, Sherman-Morrison-Woodbury), global minimum-variance portfolios | `references/sparse-regularized-portfolios.md` |
| Quantile regression (check-function loss), CVaR definitions and its LP/greedy computation, the nu-SVC = CVaR minimization equivalence, CVaR-deviation, mixed quantile regression, and the explicit tau/alpha notation-translation table | `references/quantile-cvar-methods.md` |
| AR(1) closed-form KLT eigenvalues/eigenvectors, the eigenvector root-finding equation, subspace (eigenvector-level) quantization for sparse eigenportfolios | `references/ar1-eigen-kernel.md` |
| Stochastic-volatility option-pricing asymptotics (LPP, Lewis, FPSS expansions), the Merton problem under stochastic volatility, correlated Poisson processes (common shock model, backward simulation, Frechet-Hoeffding extreme joint distributions) | `references/stochastic-processes-jumps.md` |
| Kendall's tau, Pearson/Huber correlation, copulas, tail dependence, Granger-causality misspecification tests (linear and Diks-Panchenko) | `references/dependence-measures.md` |

## Running the verification scripts

All four scripts need only `numpy` and `scipy` (no `cvxpy`; linear programs use `scipy.optimize.linprog(method="highs")`, nonlinear/QP-type problems use `scipy.optimize.minimize`). Three of the four run in under 15 seconds on the reference environment; `verify_dependence_and_poisson.py` takes roughly 15-30 seconds, because two of its checks (heavy-tailed power comparison, and a finite-horizon Monte Carlo grid search for the Merton problem) need a larger number of Monte Carlo paths for an honest, non-saturated comparison. Each script prints an explicit `[PASS]`/`[FAIL]` line per sub-check, followed by a summary, and uses fixed seeds, so a clean run should reproduce the same pattern every time. A `[FAIL]` on a check that is not explicitly marked `MUTANT` means something in the surrounding reference material should be re-examined before being trusted, not silently worked around; every script also includes deliberate mutants (checks expected to fail) to demonstrate that the comparison methodology has the power to catch the kind of error it is meant to catch.

| Script | Covers | Checks / assertions |
|---|---|---|
| `scripts/verify_sparse_portfolios.py` | ch. 2, 3, 6 | 8 check functions, 48 assertions |
| `scripts/verify_quantile_cvar.py` | ch. 4, 10, 11 | 6 check functions, 42 assertions |
| `scripts/verify_ar1_kernel.py` | ch. 5 | 2 check functions, 25 assertions |
| `scripts/verify_dependence_and_poisson.py` | ch. 7 (one check), 8, 9 | 5 check functions, 28 assertions |

Run any of them with `python <script_name>.py` from the `scripts/` directory.

## Relationship to other skills in this project

- **`stochastic-calculus-shreve`**: this book's chapter 7 (stochastic-volatility option-pricing asymptotics) and chapter 9 (Poisson-process correlation) build directly on foundational material that skill already covers in depth -- Black-Scholes, local/stochastic volatility SDEs and PDEs, and Poisson/compensated-process foundations. `references/stochastic-processes-jumps.md` cross-references that skill's specific files rather than duplicating that material; only the genuinely additional content (the LPP/Lewis/FPSS asymptotic-expansion framework, the stochastic-volatility Merton problem, and the Poisson-correlation/backward-simulation/Frechet-Hoeffding results) is developed here.
- **`prado-afml-modelling`**: this book's chapter 6 (regularized covariance/precision estimation) and chapter 2 (sparse/ridge/lasso Markowitz weights) address the same underlying problem as that skill's Hierarchical Risk Parity (HRP) material -- fragile high-dimensional covariance matrices -- with a different remedy (regularize-and-invert here, vs. avoid-inverting there); these are complementary, not a merge.

## Source and limits

This skill paraphrases the book; it does not reproduce the book's own sentences, and equation numbers are given only because they matter for readers checking the source against the book itself, using the book's own printed numbering. Two confidence tiers are used throughout `references/`, tagged inline as `[script]` or `[book-only]`: every independently-checked claim here has a reusable script behind it.

**`[script]` -- independently re-derived by one of the four scripts under `scripts/` (21 check functions total, 143 individual assertions including negative-control mutants, combined runtime under a minute):**
- Ridge-regularized tangency portfolio closed form and its unregularized limit; the ridge-inverse eigenvalue shrinkage-factor identity; lasso Markowitz via a split-variable QP; the Box-Tiao generalized-eigenvalue predictability criterion, including the transpose placement in its own closed-form matrix `A1'*A0^-1*A1`, checked against a ground truth computed only from the simulation's known VAR(1) coefficient matrix and innovation covariance (via the discrete Lyapunov equation), never from the sample autocovariances the matrix under test is itself built from; the AR(1) crossing-rate cosine formula; the Sherman-Morrison-Woodbury factor-precision identity; the column-by-column Gaussian precision identity; the global-minimum-variance portfolio closed form (all ch. 2, 3, 6 -- `scripts/verify_sparse_portfolios.py`).
- The finite-scenario CVaR greedy closed form against its own LP, including the specific bracket-placement in eq. 10.7; the quantile-regression check-function-vs-LP algebraic identity; the mixed-quantile-regression bracket-grouping identity in eq. 11.42; the CVaR-deviation-vs-CVaR cross-chapter translation; the ch. 4-vs-ch. 10/11 notation-translation identity; the nu-SVC-equals-CVaR-minimization equivalence (all ch. 4, 10, 11 -- `scripts/verify_quantile_cvar.py`).
- The AR(1) closed-form KLT eigenvalues and eigenvectors against a direct numerical eigendecomposition; the subspace-quantization mean-squared-error formula (ch. 5 -- `scripts/verify_ar1_kernel.py`).
- The classical constant-volatility CRRA Merton allocation formula that ch. 7 claims its own zeroth-order term reduces to (the script checks the classical formula itself, not the reduction claim, which remains `[book-only]`); the Gaussian-copula Kendall's-tau mapping and Kendall's-tau-vs-Pearson power under heavy tails (ch. 8); the Frechet-Hoeffding extreme joint distributions, confirmed exactly optimal via a transportation linear program, and the backward-simulation linear-in-time correlation result (ch. 9 -- `scripts/verify_dependence_and_poisson.py`).

**`[book-only]` -- read from the book and transcribed carefully, with no independent numerical or symbolic check in this skill:**
- Ch. 1's entire survey content (no numbered formulas).
- Ch. 2: the general `Lp`/group-sparse norm family, index tracking, the rebalancing-cost penalty, and the optimal-forecast-combination formulation (including its flagged limitation that the L1 penalty cannot actually tune sparsity once the simplex constraints are imposed); the empirical Fama-French Sharpe-ratio comparisons.
- Ch. 3: the SDP relaxations of the cardinality-constrained mean-reverting-basket problem, the Brickman/Barvinok tightness result (explicitly called "mostly anecdotal" by the chapter itself), the undefined symbol `B` in one SDP constraint (flagged, not resolved), the Jurek-Yang continuous-time position-sizing rule, and the empirical implied-volatility study.
- Ch. 4: the group-OMP and quantile-group-OMP greedy algorithms, the Markov-switching VAR and Bayesian hierarchical group-lasso EM algorithm (this one specifically lower-confidence: its exact equation layout is less certain than the rest of the chapter's formulas), the empirical iShares study, and the possible inconsistency noted in the chapter's own Rand-index-style statistic's stated direction.
- Ch. 5: the chapter's own fast Cauchy-integral-based root-finding method's specific algorithm and claimed `O(N)` complexity (the destination formulas it feeds are independently checked, but not this specific method for reaching them); the three-step estimation procedure's `rho`-estimation step; the NASDAQ-100 empirical eigenportfolio study and its comparison against other sparse-PCA variants.
- Ch. 6: POET's and TIGER's specific algorithmic steps and minimax convergence rates (the underlying factor-model and column-regression identities they build on are independently checked); the factor-pricing and power-enhancement tests; the S&P 500 and crisis-period empirical applications.
- Ch. 7: the general LPP/Lewis/FPSS asymptotic-expansion machinery itself, the chapter's own Heston benchmark comparison, and the claim that its zeroth-order Merton-problem term reduces to the classical formula (only that classical formula itself is independently checked, not the reduction); this chapter's own overlap with `stochastic-calculus-shreve`-covered foundations is covered by, not duplicated from, that skill.
- Ch. 8: the misspecification tests (Ljung-Box, Box-Pierce, McLeod-Li, Engle LM, BEKK/VECH-GARCH), the Diks-Panchenko nonlinear Granger-causality statistic and its bias-correction argument relative to Hiemstra-Jones, Sklar's theorem and the IFM copula-fitting method, the Archimedean copula family, and the tail-dependence formula (carefully re-checked against the chapter's own formula and correctly transcribed here, but not independently re-derived by simulation).
- Ch. 9: the common-shock model's non-negative-correlation structural limitation (Proposition 9.3) and its proof; the Poisson-Wiener extension of backward simulation.
- Ch. 10: the SVM-family formulations' own derivations beyond the central nu-SVC/CVaR equivalence (which is checked); the stated generalization bounds (Theorem 10.4-10.5); the distributionally- and measurement-wise-robust optimization extensions, including the elastic-net-recovering special case.
- Ch. 11: the error-decomposition theorem and the least-squares/median-regression special cases; the nonconvex robust-regression variants (LMS, LTS, two-tailed VaR-deviation regression); the named applications (index tracking, CDO hedging, radiation-therapy planning, mortgage-pipeline hedging, style classification).

A few items are flagged in their `references/` file as unresolved or lower-confidence rather than silently upgraded to "checked": the undefined symbol `B` in ch. 3 (noted above), the ch. 3 Box-Tiao `A_1` transpose inconsistency (noted above, checked against a VAR(1) ground truth), ch. 4's Rand-index-direction inconsistency, and ch. 4's Markov-switching/EM material's lower read-confidence.

This skill paraphrases; nothing in `references/` copies the book's sentences verbatim except the `formula_notation` blocks, which are the one deliberate exception to that rule. Equation references (e.g. "eq. 10.7") point to the book's own numbering, for readers checking the source, not to any intermediate document.
