---
name: prado-afml-modelling
description: Use this skill for ANY financial or time-series machine learning modelling task where a result is called valid, predictive or tradable. Triggers on labeling (triple barrier, meta-labeling, trend-scanning, event sampling, CUSUM), time-series cross-validation (purging, embargo, leakage, overlapping labels), sample weights, bootstrap, fractional differentiation, feature importance (MDI, MDA, SFI, clustered), hyper-parameter tuning, backtesting (walk-forward, combinatorial purged CV, PBO), overfitting, Sharpe deflation (PSR, DSR), multiple testing, selection bias (Sidak's correction, effective number of trials), bet sizing, strategy risk, hierarchical risk parity, nested clustered optimization, optimal number of clusters, correlation denoising/detoning, structural-break/entropy/microstructure features. Use it before running a backtest, before reporting a Sharpe or accuracy, and whenever someone says a model, factor or signal "works". Paraphrased from Lopez de Prado's AFML and MLAM, with tested scripts.
---

# Modelling financial data with López de Prado's discipline

This skill is a decision procedure from raw data to a validated claim. It is a paraphrase of two books' methods (in my own words): Advances in Financial Machine Learning (AFML), which this skill was originally built on, and a second book by the same author, Machine Learning for Asset Managers (MLAM), folded in where it adds genuinely new material rather than restating AFML. The core belief: finance data is short, noisy and heavily reused, so a flexible model will always find a pattern, and the work is to estimate how much of what you see is selection. Every step below exists to stop one named failure.

Open a reference only when you reach that step. They are short.

Legend used throughout the reference files: a bracketed chapter tag such as `[c16 ...]` or
`[OPS/c11 ...]` marks AFML material; a tag such as `[MLAM c4]` marks material from the second
book, MLAM. Within a reference file, `[script]` marks a claim checked by a script in this
skill's own `scripts/` folder (the exact function is named alongside the tag); `[book-only]`
marks a claim read from one of the two books and not independently re-derived or re-run here.
"Own wording", "own check" or "own sketch" marks something this skill adds itself, not stated
by either book.

| Need | File |
|---|---|
| bars, point-in-time data, event sampling, triple barrier, meta-labels, trend-scanning labels | references/data-and-labels.md |
| overlapping labels, uniqueness, sequential bootstrap, class weights, fracdiff, bagging | references/weights-and-bootstrap.md |
| purged CV, embargo, scoring, importance (MDI/MDA/SFI, clustered feature importance, NegAL/PWA), tuning | references/purged-cv-and-importance.md |
| backtests, CPCV, PBO, synthetic data, hygiene rules, precision/recall/theta, effective number of trials, Sidak's correction | references/backtesting-and-overfitting.md |
| Sharpe, PSR, DSR, bet sizing (including ensemble bet sizing), strategy risk, report statistics | references/statistics-and-sizing.md |
| HRP, tree clustering, correlation and covariance conditioning, pointers to NCO and the optional Kendall's-tau distance | references/clustering-and-structure.md |
| Marcenko-Pastur denoising and detoning of a correlation matrix | references/denoising-and-detoning.md |
| information-theoretic distance metrics (entropy, KL divergence, variation of information), optimal number of clusters (ONC), optional Kendall's-tau HRP distance | references/distance-metrics-and-clustering.md |
| nested clustered optimization (NCO) | references/nested-clustered-optimization.md |
| structural breaks, entropy, microstructure features, parallel compute | references/features-and-compute.md |
| book map, front and back matter, exercises, listing status, bibliography problems | references/coverage-and-appendices.md |

Script: `scripts/purged_kfold.py` (own implementation, numpy only): `purged_kfold`, `concurrency`, `avg_uniqueness`, `uniqueness_weights`, `circular_shift_max_null`. Test: `python -I -X utf8 scripts/purged_kfold.py` (also `test_purged_kfold.py`). Import it by path; it has no dependencies beyond numpy.

Script: `scripts/mlam_cluster_denoise_nco.py` (own implementation, needs numpy, scipy and
scikit-learn, unlike the numpy-only scripts above): Marcenko-Pastur denoising and detoning
(`find_max_eval`, `denoised_corr_constant`, `denoised_corr_targeted`, `detone`), the Optimal
Number of Clusters algorithm (`cluster_kmeans_base`, `cluster_kmeans_top`,
`variation_of_information`), and nested clustered optimization (`opt_port`, `nco`). Test:
`python -I -X utf8 scripts/mlam_cluster_denoise_nco.py` (also `test_mlam_cluster_denoise_nco.py`).

## Step 0. State the claim and the trial counter before touching data

Write down, in one sentence, what would count as a valid result (a hit rate, a Sharpe, an importance ranking) and against what null. Open a trial log now. Every variant you run on the dataset (feature set, label rule, threshold, model, window, parameter) is one row. The count of trials is an input to the final claim, and it cannot be reconstructed afterwards. A discovery reported without its trial count cannot be judged (the book's third law of backtesting).

Gate 0: claim sentence written, trial log exists, one person owns the count.

## Step 1. Data integrity

Do this before any model.

1. Index every fact by the moment it was first knowable, not the period it describes. Fundamentals reach the market weeks after the period end. Revised or back-filled values leak the future; keep each release and its date and join the latest value public at each timestamp (an as-of join).
2. Check survivorship, look-ahead in timing (signal from a close, fill at that same close), outliers, and shorting or funding costs.
3. For a futures roll, use rolled series for P&L and raw prices for sizing. A rolled price can go negative; compute returns from rolled changes over the previous raw price and rebuild an index.
4. For baskets and spreads with changing weights, build a value path of one unit invested (the "ETF trick") so changes equal P&L, with costs kept outside it.

Gate 1: every column has a known-at timestamp and nothing dated later than the decision time can reach a row.

## Step 2. Sampling clock and events

- Prefer dollar or volume bars over time bars for modelling: their returns are closer to IID and bar counts stay stable when price or share counts change. Information-driven (imbalance, run) bars sample more when one-sided flow appears.
- Do not feed every bar to the learner. Sample at moments a decision could be taken, for instance with a symmetric CUSUM filter. Its threshold is a tuned parameter and counts as a trial if chosen by performance.

Gate 2: the sampling rule is stated and fixed before labels are inspected.

## Step 3. Labels

- Avoid fixed-horizon sign labels with a constant threshold. They ignore volatility and the path.
- Use the triple barrier: profit-take and stop-loss set as multiples of a rolling volatility estimate, plus a maximum holding time. First touch decides the label. The vertical-barrier label (sign of return versus zero) is a design choice; try and report both.
- Every label now spans an interval [t0, t1]. Record t1 for every row. This is the single most important column for everything downstream.
- If a rule or human supplies the side, use meta-labeling: the secondary model predicts whether to act (binary), the primary side stays, size comes from the probability. Measure the gain against the unfiltered primary model on the same test set (precision, recall, F1), not against nothing.
- Drop labels rarer than a stated minimum fraction only consciously, and log it.

Gate 3: t1 exists for every row; barrier multiples, horizon and label rule are fixed and logged.

## Step 4. Weights, bootstrap, features

1. Overlap makes rows non-independent. Compute concurrency and average uniqueness from t0/t1 (script: `avg_uniqueness`). If mean uniqueness is far below 1, plain bootstrap and out-of-bag scores mislead.
2. Weight rows by uniqueness, or by absolute attributed return for sign labels (script: `uniqueness_weights`). With a neutral small-return class this weighting misbehaves; drop that class. Optionally decay weights over cumulative uniqueness, not clock time.
3. For bagged models cap the bag size near mean uniqueness or use a sequential bootstrap. Use balanced class weights (balanced_subsample inside bags).
4. Make level features stationary with minimal memory loss: fixed-width fractional differentiation, taking the smallest d that passes a stationarity test on the cumulative series. Do not default to d = 1. Stationary does not mean predictive.
5. Regime, entropy and microstructure features are features, not proof. Run structural-break tests (CUSUM, SADF) on log prices, because raw prices tie volatility to the level; SADF needs roughly T squared regressions, so budget it. Entropy estimates need an encoding first (binary, quantile or sigma). Quantile codes read higher than sigma codes. The book says only that the sample must be much longer than the word length. In a reference check (references/features-and-compute.md) the plug-in estimator read low on a short sample: 0.866 bit at n = 200 against 1.000 bit at n = 200,000, word length 8. Microstructure estimators (tick rule, Roll, Kyle lambda, VPIN) depend on the data source, so check each against a labelled reference such as an exchange aggressor flag before using it.

Gate 4: mean uniqueness reported; bag size and weights chosen from it.

## Step 5. Cross-validation that does not leak

- Never shuffle. Never use plain k-fold or cross_val_score defaults on overlapping labels.
- Use purged k-fold with embargo (script: `purged_kfold`). Purge any training row whose label span touches the test span; embargo training rows that start shortly after the test span. The book says a width of about 0.01 T (1 percent of the bars) often suffices, and asks you to confirm it by checking that the score stops improving as k grows. Treat it as a rule of thumb and check it on your own data.
- Residual leakage test: if the score keeps rising as k grows toward the number of bars, the score is feeding on leaks. After purging it should flatten.
- Expect scores below naive k-fold. The lower number is the honest one.
- Score hyper-parameter searches with sample-weighted negative log loss when bet size follows confidence, which is the book's own suggestion for investment strategies (section 9.4). Use F1 for meta-labels. For other applications the book's snippets use negative log loss, and it calls accuracy the standard score with a more intuitive reading. Which score fits equal-size bets is left open by the book (exercise 9.6), so do not treat accuracy as settled there. Write your own scoring loop if the library does not pass weights to the scorer, and check the installed version first.
- Search with a grid for few parameters; randomized search with log-uniform draws for scale parameters when there are many. Every node searched is a trial.

Gate 5: leakage test run, k chosen, purged folds used for every fit, search size recorded.

## Step 6. Research with importance, not backtests

The book's rule: a backtest is a sanity check, not a research tool. Research happens with out-of-sample feature importance.

1. Fit with purged CV. If the score is poor, stop; do not backtest.
2. Compute importance three ways, because each fails differently: MDI (fast, in-sample, tree only, diluted by substitutes), MDA (permutation of one column out of sample, understates substitutes, can say nothing matters), SFI (one feature at a time, misses interactions).
3. Orthogonalize with PCA first if features are collinear, then compare the label ranking to the label-free PCA ranking with a weighted Kendall tau. Agreement is only a weak heuristic: a variance ranking can agree with any importance that tracks the dominant directions, so it does not show out-of-sample validity.
4. Validate the importance method on synthetic data with known informative, redundant and noise columns before trusting it on real data.
5. Ask the research questions: important always or in regimes only; what switches it; does it hold across related instruments; which features rank high across the whole universe. Stack instruments when possible (stacked importance): more data, less outlier sensitivity, and no averaging step that can swap ranks.
6. When features are collinear, clustering them first (clustered feature importance, purged-cv-and-importance.md) is an alternative to PCA orthogonalization for spreading credit fairly across substitutes.

Gate 6: importances exist from at least two methods on purged folds, noise features rank below real ones in the synthetic check.

## Step 7. Backtest once, fully specified

- Do not run a backtest until the model is fully specified. If it fails, start over and do not reuse its result to tune (the restart rule of chapter 11, section 11.5, which Snippet 11.1 names the second law; the three law headings are Snippets 8.1, 11.1 and 14.5).
- A single walk-forward path is one noisy draw and depends on data order. Prefer combinatorial purged cross-validation (CPCV): N groups, k test groups, C(N,k) splits, C(N-1,k-1) paths; report the distribution of per-path Sharpe ratios.
- Cost and capacity: report turnover, leverage, average holding period, bets (not trades), long ratio, correlation to the universe, return on execution costs.
- Where the process is plausibly mean reverting and only exits are in question, calibrate profit-take and stop from a fitted Ornstein-Uhlenbeck process on simulated paths instead of tuning them on history. The book states that there is no optimal trading rule in the zero-equilibrium case (section 13.6.1). For a discrete Ornstein-Uhlenbeck price it conjectures a unique optimal rule; that conjecture is unproven. Near a random walk the rule surface is almost flat, and calibrating it to history becomes a backtest-overfitting exercise, so accept a suboptimal rule.

Gate 7: one pre-registered backtest design; paths, not a path; costs included.

## Step 8. Correct for selection, then claim

1. Count effective independent trials N honestly and gather the variance of the trial Sharpe ratios. Clustering the trials' correlation matrix with the Optimal Number of Clusters algorithm (distance-metrics-and-clustering.md) is one concrete way to get both, detailed in backtesting-and-overfitting.md; apply Sidak's correction (same file) for the familywise significance level at that N.
2. Compute the deflated Sharpe ratio: probabilistic Sharpe against the expected maximum of N unskilled trials. Use non-annualized Sharpe, observed skew and raw kurtosis. Require above 0.95.
3. If you hold a matrix of all trial P&L series, estimate the probability of backtest overfitting by combinatorially symmetric CV.
4. For a best-of-N signal, run the family-wise max-null (script: `circular_shift_max_null`): shift returns circularly against the whole signal set and compare the best observed statistic to the null distribution of the best. This respects autocorrelation and cross-signal correlation.
5. For strategies with explicit exits, compute the implied precision for the target Sharpe and bootstrap the probability that true precision lies below it. Discard above 5 percent (a practice threshold the book uses, not a derived result).
6. Size positions from probabilities (z of the hit probability against the null, mapped through the normal CDF), average active bets and discretize, to cut turnover. Average the sizes of all bets still active rather than overwriting an older bet when a new one arrives, and round sizes to a step to cut jitter. Ties round away from zero; this is a choice of this skill, because the book fixes no tie rule. For a forecast held against a market price, a dynamic size with a breakeven limit price is one option (book chapter 10).

Gate 8: reported number is the deflated or family-wise adjusted one, with N stated. If any gate failed, say which, and downgrade the claim to "hypothesis".

## The gate checklist (copy into any modelling report)

- [ ] G0 claim, null and trial log defined before data work
- [ ] G1 point-in-time data, no later-dated information in any row
- [ ] G2 sampling and event rule fixed
- [ ] G3 every row has t0 and t1, label rule logged
- [ ] G4 uniqueness measured, weights and bag size derived from it
- [ ] G5 purged and embargoed CV, no shuffling, leakage test passed
- [ ] G6 importance from two or more methods, synthetic control passed
- [ ] G7 single specified backtest, multiple paths, costs in
- [ ] G8 selection-adjusted statistic (DSR, PBO, family-wise p) with trial count
- [ ] G9 sealed hold-out opened once, result reported whatever it says

## After a claim passes: lifecycle (book chapter 1)

1. Embargo: run the frozen strategy on data after the backtest end date. Promote only if results are consistent with the backtest.
2. Paper trading on a live feed, to catch parsing, computation and execution delays.
3. Graduation: trade a real position, alone or in an ensemble, with precise measurement of attributed risk, return and cost.
4. Re-allocation: adjust allocation often and automatically. Start small, raise it while performance holds, and cut it as performance decays.
5. Decommissioning: stop after long underperformance that undermines the supporting theory. Run new versions beside old ones and pass each version through the same stages.

## Failure patterns to name out loud

- A high Sharpe that "replicates" on the same dataset: replication on the same data does not test selection across trials.
- Fixing the pipeline after seeing the hold-out: the hold-out is now training data.
- Performance rising with k in cross-validation: leakage.
- All importance methods agreeing because all share the same leaked folds.
- Reporting the best of several windows, thresholds, or walk directions without the rest.
- Treating a stationary feature as a predictive one.
- Counting trades as independent bets.
- Neutral-class labels combined with return weights.
- Calling a model result a thesis. A model result supports an investment thesis only if an economic mechanism says who loses money to you.
- Choosing between walk-forward and cross-validation results, or between a series and its reverse, by which one looks better. Disagreement between orders is itself a sign of overfitting (book chapter 12).
- Treating the best node of a grid as the global optimum of a continuous problem. A grid search is global only over its own grid (caveat of this skill; chapter 21 presents its discretised search as global).

## Quick procedure for a small task

If the task is small (one signal, one asset), still do: G0 log, G3 t1 column, G5 purged folds with the script, G8 family-wise p over every variant tried. Four gates, ten minutes, and it catches most false discoveries.

## Source and limits

Everything here paraphrases the chapters of two books, both by the same author: Advances in
Financial Machine Learning (AFML), read from an authorized copy, and Machine Learning for
Asset Managers (MLAM), folded in afterward where it adds genuinely new material rather than
restating AFML. Unless a reference file says otherwise, "the book" inside an AFML-tagged
section (`[c..]`, `[OPS/c..]`) means AFML, and "MLAM" is named explicitly wherever the second
book is the source, so the two are not conflated. About half of MLAM restates AFML material
already covered here (for instance, MLAM's own Sharpe-ratio-statistics chapter matches the
formulas already in statistics-and-sizing.md and backtesting-and-overfitting.md almost
exactly); that restated half is deliberately not duplicated, and only MLAM's new material
(denoising and detoning, the new distance metrics, the Optimal Number of Clusters algorithm,
nested clustered optimization, clustered feature importance, trend-scanning labels, ensemble
bet sizing, and the precision/recall/theta, effective-trials and Sidak's-correction material)
was added as new reference content or new sections.

For AFML: the text extraction lost almost all code listings (Snippet 5.3 survives in full, Snippet 20.7 flattened); the printed listing images are legible and are the source of truth where a reference file says they were checked and dropped formula signs in places; reference files flag the places where a formula was reconstructed. Numerical results quoted in references are the book's, not re-run, unless a reference says it was checked. The book's scikit-learn library citations carry no dates in the extracted text, so check each against the installed version. Table 1.1's X-mark columns were lost in the extraction and are not used (references/coverage-and-appendices.md). Figure content was not checked; the snippet bodies (95 listing images) and the printed-formula roots of chapters 12, 13, 14 and 19 were read, and the chapter 21 scope conflict and the chapter 22 cost multipliers are closed in references/coverage-and-appendices.md (sections 9 and 10). No code snippet is reconstructed; one script of this skill's own (c21_1.py) tests counting claims. Reference digests paraphrase verbatim spans of 12 or more words. The 0.01 T embargo figure is a rule of thumb that the book says often suffices, not a usual size.

For MLAM: several of its own printed code listings carry known defects, noted where relevant
rather than left as open questions: an RMSE figure in its chapter-2 denoising comparison reads
correctly as about 5.56 percent, not 0.04 percent; a scatter-plot call in its chapter-5
trend-scanning illustration uses an undefined plotting variable, fixed by reading the intended
argument as the t-value series; its chapter-4 higher-level clustering function's own printed
accept/reject comparison is biased toward accepting a re-split, detailed in
distance-metrics-and-clustering.md; its chapter-8 Monte Carlo validation of the
expected-maximum-Sharpe theorem states 10,000 simulations in prose but runs 1,000 in the
printed code, and this skill follows the code's 1,000 wherever that experiment is referenced;
and its chapter-7 NCO experiment's prose states fifty securities in ten blocks while its own
code runs ten blocks of fifty securities each (500 securities), and this skill follows the
code. MLAM's new reference files paraphrase everything except formulas, which are kept
verbatim and marked as such.

Not book methods, so not attributed to either book: the circular-shift family-wise null (Step 8, item 4) and the sealed hold-out practice (gate G9). The chapter map, corrections and open claims for AFML are in references/coverage-and-appendices.md.
