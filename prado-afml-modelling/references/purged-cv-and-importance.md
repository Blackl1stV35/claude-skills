# Purged CV, feature importance, tuning (chapters 7 to 9)

Own wording. The book's listings for chapters 7 to 9 are absent from the text extraction but legible in the listing images. Snippet 7.3 defines the purged splitter with 3 splits and no embargo by default. Snippet 7.4 (cvScore) passes class labels and test weights to the log-loss scorer and leaves the splitter arguments defaulting to None. This file reproduces no book code. Code in this file is my own and was run under
`python -I -X utf8`. Working implementation: `scripts/purged_kfold.py::purged_kfold`.
Its test, `scripts/test_purged_kfold.py`, passed on 2026-11-14.

## Why ordinary CV fails (chapter 7, section 7.3)

- The book names two causes. (1) Labels built over overlapping spans are not IID, so a
  training row can carry information about a test label. (2) The same test set is
  reused across many development rounds, so selection bias builds up (see
  backtesting-and-overfitting.md).
- Leakage needs the (feature, label) pair to match, not the features alone. Two rows
  whose features overlap but whose labels are independent do not leak.
- Under leakage an irrelevant feature can look predictive, which creates false
  discoveries. With a predictive feature, leakage inflates the score.
- The book also asserts that published k-fold results in finance are usually
  unreliable and that CV can add to overfitting through tuning. Chapter 7 argues these
  points; it does not demonstrate them.
- Remedies named in the book: purging and embargo (below), and limits on how much a
  model can exploit leaks: early stopping in base estimators, bagging with max_samples
  set to the average uniqueness, and sequential bootstrap (chapter 4).

## Purging and embargo (chapter 7, sections 7.4.1 to 7.4.2)

- Baseline k-fold (book 7.2): split into k subsets; for each, train on the others and test
  on it; collect the k scores. For a binary classifier, accuracy above one half beats a fair
  coin. The book says purged k-fold is needed for tuning, backtesting and evaluation alike.
- Record each label's span [t0, t1], the closed interval over which its outcome is
  decided. Two labels are concurrent when they depend on a common draw; purging uses
  that overlap. Split the sample into k test folds in time order. Never shuffle.
- Purge: a training label i overlaps a test label j exactly when t_i0 <= t_j1 and
  t_j0 <= t_i1. The book lists three cases: i starts inside j, i ends inside j, or i
  contains j. I checked by brute force on 20,000 random integer interval pairs that
  these three cases agree with the closed-interval test in every pair, so the list is
  complete. A contiguous test block can be purged with one span, from its first to its
  last observation.
- Embargo: when purging does not stop leakage (serial correlation in features can carry
  past the test end), drop training labels that start within h after a test span ends.
  Training labels that end before the test starts need no embargo, because their
  information was available at test time. Implementation in the book: extend each test
  label's end from t_j1 to t_j1 + h, then purge.
- Size of h: the book says h of about 0.01 T (1 percent of the number of bars) often
  suffices, and asks you to confirm it by checking that the score stops improving as k
  grows. This is a rule of thumb, not a derived constant.
- Leakage check: increase k toward the number of bars. If the score keeps rising, the
  backtest is probably profiting from leaks. After purging and embargo it should level
  off at some k. A lower score than shuffled k-fold is the honest result.
- Working steps:
  1. For each test label, record its span.
  2. Drop training labels whose span meets a test span under the three-case rule.
  3. For a contiguous test set, purge with a single span.
  4. Extend each test end by h, purge again for the embargo.
  5. Fit, predict, score with weights, and repeat the leakage check across k.

## Library traps (chapter 7, section 7.5)

- Some scorers lose classes_ when labels are pandas objects, because scikit-learn
  converts them to numpy internally.
- cross_val_score passes sample weights to fit but not to the log-loss scorer, so a
  weighted fit can be scored unweighted. The book's workaround is its cvScore wrapper,
  which it recommends over cross_val_score until the issues are fixed. The book cites
  scikit-learn issue numbers for these; I did not check them live.
- Use a hand loop: fit with weights, predict probabilities, score with weights. Tested
  sketch (perfect predictions give 0, coin-flip predictions give minus ln 2):

```python
import numpy as np

def weighted_nll(y, proba, classes, w):
    idx = {c: i for i, c in enumerate(classes)}
    p = np.clip(proba[np.arange(len(y)), [idx[v] for v in y]], 1e-15, 1)
    return -np.average(-np.log(p), weights=w)      # higher is better (negative log loss)
```

## Feature importance (chapter 8)

- Maxim (the book's first law of backtesting): a backtest is not a research tool;
  feature importance is. Run importance before any backtest.
- Sequence: fit a classifier under purged, embargoed k-fold, score it out of sample,
  then ask which features drive the score. Follow-up questions: is the importance
  stable over time and across regimes; does it transfer to related instruments and
  asset classes; which features rank high across the whole universe.
- Substitution effect: a feature's measured importance falls when a related feature is
  present. This is the machine-learning cousin of multicollinearity. The mirror problem
  is the joint effect: features that work only together can be missed when each is
  scored alone.

### MDI (mean decrease impurity)

- In-sample, tree ensembles only, and the default in scikit-learn's random forest. Each
  split's impurity decrease is credited to its feature and averaged over trees. Values
  sum to 1 and lie in [0, 1]. Fast, and can be computed on the fly.
- Masking: some features are systematically passed over by the trees. Remedy: restrict
  each split to one randomly chosen feature (max_features = 1).
- A feature never chosen gets an artefact zero. Treat it as missing, not as zero.
- Every feature gets positive importance, including pure noise, because MDI is
  in-sample.
- Two identical features each get about half the credit, because each is drawn with
  equal chance.
- Bias toward predictors with many categories (the book cites Strobl et al. 2007 and
  White and Liu 1994).

### MDA (mean decrease accuracy, permutation)

- Out of sample and works with any classifier. Fit on purged training folds, score on
  the purged test fold, shuffle one test column, and record the drop in score relative
  to the best possible score (log loss 0, accuracy 1). Average over columns and folds.
- Score choice: the text prefers F1 for meta-labelling (chapter 14), but the printed Snippet 8.3 only
  accepts negative log loss (default) or accuracy, so F1 needs your own extension.
  If the score is not a metric, read the output as a ranking only.
- Can be negative. Can label every feature unimportant. Understates substitutes.
- More CV splits reduce the spread at roughly proportional cost. The book suggests
  moving from 10 to 100 splits; I have not tested that here.

### SFI (single-feature importance)

- Purged CV score of each feature alone. No substitution effects, but joint and
  hierarchical effects are lost, so an informative pair can beat a bag of single-feature
  models. Can also label everything unimportant.

### Orthogonal features (PCA)

1. Standardise each column. Centring acts like an intercept, and scaling makes the
   analysis about correlations rather than variances.
2. Eigendecompose Z'Z, sort the eigenvalues, and form P = ZW. P'P is the diagonal of
   eigenvalues (my check agrees to about 1e-12).
3. Keep the smallest number of components that explain at least 95 percent of the
   variance.
4. Dropping small-eigenvalue components reduces dimension and can speed up learning.
   Run MDI, MDA and SFI on P. Orthogonal components remove linear correlation among the
   features, which is my reading of why this helps substitution. Nonlinear dependence is
   not covered by this step.

### Agreement check (label-free against supervised ranking)

- Rank features by eigenvalue order (no label) and by supervised importance, then
  compare with a weighted Kendall tau with hyperbolic weights. The weights emphasise the
  top of the ranking, which plain Kendall does not.
- Agreement is a heuristic, not proof. The book reads it as evidence against overfitting,
  but a variance ranking can agree with any importance that tracks the dominant
  directions.
- Orientation matters: both inputs must point the same way, larger meaning more important, or the
  tau sign flips. The printed Snippet 8.6 does this by feeding scipy weightedtau the inverse of the
  PCA rank vector, since rank 1 is the most important and would otherwise count as the smallest. In my check, reversing one ranking gave tau of minus 1.0.
- Weighting, own check (40 items, scipy weightedtau, seed 3): scrambling the ten highest
  values lowered weighted tau to 0.86 (plain Kendall 0.95). Scrambling the ten lowest gave
  0.98 (plain 0.94). Disagreement at the top costs more.
- The book's example reports tau about 0.82 and Pearson about 0.85 (its Figure 8.1, which
  I cannot check). Its p-value below 1e-150 needs at least about 539 points. With 40
  points the same r gives p about 4e-12. Do not quote a p-value that the stated sample
  cannot produce.

### Parallel versus stacked importance (several instruments)

- Parallel: fit per instrument, then aggregate. Easy to run in parallel. Substitution can
  swap ranks across instruments and inflate variance. Averaging over a large universe
  damps this.
- Stacked: transform each instrument comparably (for instance rolling standardisation over
  a trailing window), pool the data, and fit once. Gains: more data, no averaging step,
  less sensitivity to outliers, and no dampening from substitution. Cost: memory and
  compute. The book prefers stacked. Its claim that stacking overfits less is argued,
  not shown.

### Synthetic validation (the book's experiment)

- Design: 40 features and 10,000 observations. Of the features, 10 are informative, 10
  are redundant (random linear combinations of the informative ones) and 20 are noise.
  The base classifier is bagged decision trees. Uniform importance would be 1/40.
- Book outcome (figure-based, not checkable here): MDI places nearly all informative and
  redundant features above 1/40. MDA behaves similarly with more spread. SFI ranks several
  informative features below noise, which the book attributes to joint effects.
- Conclusion: use SFI as a complement, because the three methods fail in different ways.
  Run this control, or your own version with known informative, redundant and noise
  columns, before trusting any method on real data.

### Clustered feature importance and alternative classifier scores (MLAM chapters 4 and 6)

A second book, Lopez de Prado's Machine Learning for Asset Managers (MLAM), gives a way to
extend MDI and MDA to collinear features directly, instead of relying on PCA orthogonalization
alone: cluster the features first, then score whole clusters [MLAM c6].

- Clustered feature importance (CFI): cluster the features with the Optimal Number of Clusters
  algorithm (ONC, distance-metrics-and-clustering.md), either on their correlation matrix or
  on a variation-of-information-based distance between them. Then compute clustered MDI as the
  sum of each cluster's members' ordinary per-feature MDI, and clustered MDA by shuffling every
  member of a cluster together (instead of one feature column at a time), and recording the
  drop in score. Shuffling a whole cluster at once avoids crediting or debiting a collinear
  substitute inside the same cluster for a feature's own effect, which plain MDA and MDI can
  both get wrong when features inside a cluster substitute for each other [MLAM c6].
- Optional residualization step: before clustering, a feature can be regressed on the features
  already assigned to earlier (already-formed) clusters only, and replaced by the residual, so
  that later clusters are scored net of what earlier clusters already explain. This makes the
  cluster order matter and is an extra step on top of the two-step procedure above, not a
  required part of it [MLAM c6]. `[book-only]` -- the residualization formula is read from the
  text; this skill's own check below exercises plain CFI without it.
- MLAM's own worked demonstration groups 40 synthetic features (a different mix from this
  file's own 10-informative/10-redundant/20-noise synthetic control above) and reports that
  ONC found six feature clusters correctly on that design; this is a book-reported result on a
  design this skill has not independently rebuilt, so it is reported, not re-checked, here.
  This skill's own ONC recovery numbers, on a different synthetic design, are in
  distance-metrics-and-clustering.md.
- Alternative classifier scores for MDA: instead of the negative log-loss or accuracy drop
  that this file's own MDA section above uses, MLAM gives two further scoring functions for
  permutation importance: NegAL (negative average likelihood, the mean log-probability the
  classifier assigns to the true class) and PWA (probability-weighted accuracy, an accuracy
  measure that weights each correct or incorrect call by the classifier's own confidence in it,
  rather than counting every call equally) [MLAM c6]. Either can be substituted for log-loss or
  accuracy inside the same purged-CV permutation-importance loop described above; which of the
  four scores best fits a given downstream use (for instance, equal-size bets versus
  confidence-sized bets) is a judgment call this file does not settle for either book's scoring
  options.

## Tuning (chapter 9)

- Tune with the same purged, embargoed splitter. Ordinary CV lets the search chase leaks.
- Grid search tries every combination of the listed values, and each node costs k fits.
  Use it when little is known about the structure. A 5 by 5 grid with 10-fold CV is 25
  nodes and 250 fits.
- The book's helper accepts sample weights and a grid, and can bag the tuned estimator,
  which the book recommends in general.
- Pitfalls:
  - Accuracy scoring on a heavily negative sample rewards predicting the majority class.
  - scikit-learn's pipeline fit takes keyword fit parameters, not sample weights. The
    book's subclass (Snippet 9.2) routes sample_weight to the final step. The book cites
    this as a known bug. Check the installed version.
  - Negative log loss in scikit-learn has a bug the book cites. Use the chapter 7 cvScore
    approach instead.
- Randomized search fixes the budget (n_iter draws from distributions), so irrelevant
  parameters cost little. For scale parameters (SVC C, RBF gamma) sample log-uniform.
  - Definition: x is log-uniform on [a, b] when log x is uniform on [log a, log b]. CDF
    (ln x - ln a) / (ln b - ln a). Density 1 / (x ln(b/a)). The CDF is the same for any
    log base.
  - Sampling recipe: draw u uniformly on [ln a, ln b] and return exp(u).
  - Why: a uniform draw on [0, 100] puts 99 percent of draws above 1 (analytic 0.99). A
    log-uniform on [1e-2, 1e2] puts half the draws above 1 (analytic 0.5) and a quarter in
    each of its four decades.
  - The book's test range is [1e-3, 1e3] (Snippet 9.4). The [1e-2, 1e2] range is the book's
    own, from Exercise 9.2 (C and gamma, negative log loss, 25 draws).
- Scoring:
  - Negative log loss is the average cross-entropy with the sign flipped, so higher is
    better, like accuracy.
  - Accuracy cannot separate a confident miss from a timid one. Negative log loss uses
    the predicted probabilities.
  - With confidence-sized bets, use sample-weighted negative log loss. The book argues
    that cross-entropy with weights mirrors a P&L calculation: the correct side, the
    probability as size, the sample weight as return. That is an analogy. Check it at
    backtest level before relying on it.
  - Meta-labelling: use F1. An always-negative classifier on 10 percent positives has
    accuracy 0.9 (analytic) and recall 0. Its F1 is undefined when nothing is predicted
    positive; scikit-learn reports 0 with a warning (the degenerate cases are in
    statistics-and-sizing.md). Flipping truth and predictions leaves
    accuracy and log loss unchanged but moves F1; the digest's own sketch reports about 0.47
    to 0.88 (not re-run here). F1 depends on which class is called positive, which is why
    it suits meta-labelling.
  - One hit and one miss: at confidence 0.5 the mean log loss is 0.693. At confidence 0.9
    it is 1.204, while accuracy stays at 0.5 (analytic, matches own check).
  - Ordinary use: the book's snippets use negative log loss, and accuracy is named the standard score with a more intuitive reading (section 9.4).
    Equal-size bets: the choice is posed as exercise 9.6. Do not treat accuracy as settled.
  - Comparing scoring rules by in-sample Sharpe is not evidence for either (my judgment;
    the exercises ask only for the calculation).
- Every node or draw is a trial. Add it to the trial log.

## Exercises worth doing (chapters 7 to 9)

- Chapter 7: why shuffling defeats k-fold on overlapping labels; 10-fold CV with and
  without shuffling on a random forest; the same with purged 10-fold and a 1 percent
  embargo; a second cause of CV failure besides leakage (the text names test-set reuse);
  selection bias from many configurations, and whether a validation and test split fixes it.
- Chapter 8: MDI, MDA and SFI on PCA-transformed synthetic data, and whether they agree;
  original plus PCA features together; drop the top-ranked features and measure the rank
  shift; parallel versus stacked on ten splits of a million-row synthetic set; MDI with
  masking allowed.
- Chapter 9: grid versus randomized search for an RBF SVC on 10 features (5 informative,
  5 noise), 10-fold CV, a 5 by 5 grid against 25 log-uniform draws; scoring by negative
  log loss against accuracy, and their in-sample Sharpe ratios; why the score is the
  negative of the log loss; which score suits equal-size bets.

## Revision 2026-11-14

Source: full-read digests OPS/c07, OPS/c08 and OPS/c09. Figures and numbers were checked
against the extracted text (book.json) or re-run in my own scratch checks under
`python -I -X utf8`.

Corrected:
- OPS/c07, 7.5: the scorer loses classes_ when labels are pandas objects, not numpy input.
  The earlier wording reversed this.
- OPS/c08, 8.2: the book says about 20 rounds typically find a false strategy at the 5
  percent level. Under independent tests, 20 rounds give a 64 percent chance of at least
  one false positive. The 50 percent point is about 13.5 rounds and 95 percent about 58.
  The figure of 20 is loose, not a threshold. The earlier file presented it as sufficient.
- OPS/c08, 8.3.1: the MDI bias is toward predictors with many categories. The earlier
  wording, which named only some predictors, was vaguer than the digest.
- OPS/c08, 8.5: the stacked advantages are more data, no averaging step, less outlier
  sensitivity and no dampening from substitution. The less-overfit point is the author's
  argument, not a stated result.
- OPS/c08, 8.4.2: centring acts like an intercept. The earlier orientation wording for
  the first component was not in the digest.
- OPS/c07, 7.4: a rising score points to leakage only in the probable sense. The
  digest's reading is that the backtest is probably profiting from leaks, which is
  weaker than the earlier file's wording.
- OPS/c07, 7.4.2: the embargo size is the book's rule of thumb (about 0.01 T), now
  checked against the text.
- OPS/c09, 9.3.1: the [1e-2, 1e2] range is my sketch's choice. The book's test range is
  [1e-3, 1e3]. (Withdrawn in fix round 2: the [1e-2, 1e2] range is the book's own, from Exercise 9.2.)
- OPS/c09, 9.4 and exercise 9.6: the earlier file said accuracy is the apt score for
  equal-size bets. That was stronger than the text, which leaves the choice as an exercise.
- OPS/c08, Figure 8.1: the stated p-value cannot be reproduced from a 40-point sample;
  noted with the arithmetic.

Added:
- OPS/c07: the baseline k-fold steps; concurrency as the basis of the purge; the three-case
  overlap rule with the brute-force completeness check; the embargo implementation (extend
  the test end by h, then purge); the leakage-check reading; the library traps with the
  cvScore workaround; the working steps.
- OPS/c08: the first-law maxim; the analysis sequence and follow-up questions; the
  substitution and joint-effect definitions; MDI properties and masking remedy; MDA
  scoring choices and purged-CV requirement; SFI limits; PCA steps and the 95 percent
  rule; the agreement check with orientation and weighting notes; parallel versus
  stacked; the synthetic validation with the 1/40 threshold and the SFI complement.
- OPS/c09: grid search cost and helper; the scoring-function pitfalls including the
  majority-class trap and the pipeline weight issue; randomized search and the
  log-uniform definition, sampling recipe and own checks; meta-labelling F1 and
  log-loss examples; the exercises for chapters 7 to 9.

Fix round 2 (2026-11-14, adversarial defects):
- OPS/c09, 9.2 and 9.3.1: the [1e-2, 1e2] log-uniform range is attributed to Exercise 9.2 (C and gamma, logUniform with a = 1E-2 and b = 1E2, 25 draws, negative log loss). Snippet 9.4's test range [1E-3, 1E3] is unchanged. The round 1 wording that this was my sketch's choice was wrong.
- OPS/c09, 9.4: the non-meta scoring text now says the snippets use negative log loss and that accuracy is the standard, more intuitive score. Exercise 9.6 remains open.

## Revision 2027-01-01

Source: Machine Learning for Asset Managers (MLAM), chapters 4 and 6, folded in alongside
this file's existing AFML (chapters 7 to 9) material.
- Added: clustered feature importance (CFI), clustering features with ONC before computing
  clustered MDI and clustered MDA, with the optional prior-clusters-only residualization step
  flagged as book-only and not exercised by this skill's own check. MLAM's own 40-feature,
  six-cluster demonstration is reported, not re-run (different design from this file's
  existing synthetic control).
- Added: NegAL and PWA as two further MDA scoring functions, alongside this file's existing
  negative log-loss and accuracy options.
