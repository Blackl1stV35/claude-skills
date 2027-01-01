# Overlap, weights, bootstrap, fractional differentiation, ensembles (chapters 4 to 6)

Own wording. Sources are the full-read digests of chapters 4 to 6, checked against the
book text where a digest was unclear. Bracketed keys such as [c04] name the book file.
The text extraction lacks most of the book's snippets, but the listing images for Snippets 4.1 to 4.11, 5.1, 5.2, 5.4, 6.1 and 6.2 are legible, so the methods are described here
and implemented in `scripts/labels_weights_sketches.py` (own code, numpy, pandas and
scipy only; run with `python -I -X utf8`). Functions named below are in that file, and
its `main()` runs the checks quoted here.

## Overlap and uniqueness (chapter 4.1 to 4.4)

- Labels built on forward windows share returns with their neighbours, so rows are not
  IID. The book's analogy: each test tube receives blood spilled from the following nine
  tubes [c04 4.2].
- Shortening the horizon to remove overlaps is a poor remedy. It ties the sampling
  frequency to the horizon and conflicts with path-dependent labels such as the triple
  barrier [c04 4.2].
- Concurrency c_t counts the labels whose span covers bar t. The uniqueness of label i at
  bar t is 1/c_t on its span. Average uniqueness is the mean of that over the label's span.
  It equals one over the harmonic mean of c_t over the span, and lies in (0, 1] [c04 4.3, 4.4].
- Method: build the bars-by-labels indicator matrix, sum each row to get c_t, divide each
  covered cell by c_t, then average each label's column over its span.
- Check: on the three-label example (labels covering bars 1 to 3, 3 to 4 and 5 to 6),
  `concurrency_and_uniqueness` gives c = 1, 1, 2, 1, 1, 1 and average uniqueness 5/6, 3/4
  and 1. The harmonic identity holds for each label (checked).
- Leakage: the book uses average uniqueness on the training set only. Concurrency computed
  over the whole sample can count test-period labels that overlap training labels. Purge or
  embargo (chapter 7) before using it [c04 claim list; my reading].
- Average uniqueness uses t1, so it is a training-time quantity. Never use it as a
  forecast-time feature.

## Bagging and the bootstrap (chapter 4.5)

- Drawing I items from I with replacement misses a given item with probability
  (1 - 1/I)^I. The expected distinct share is 1 - (1 - 1/I)^I. Its limit is 1 - e^-1, which
  is 0.632 and which the book writes as about 2/3. For I = 10 the distinct share is 0.651
  (my calculation) [c04 4.5].
- With K non-overlapping outcomes, each is drawn about Poisson(I/K) times. Bagged trees then
  become near-copies, and out-of-bag accuracy is inflated [c04 4.5; c06 6.3.3].
- The book lists three responses [c04 4.5]: (i) drop overlapping outcomes, which it rejects
  because it loses information; (ii) draw a bag fraction equal to mean average uniqueness,
  as with max_samples in sklearn's BaggingClassifier (the book sets max_samples from the mean
  of its uniqueness column); (iii) the sequential bootstrap, which the book calls "a third
  and better solution".
- The book says random forests lack max_samples. In the installed scikit-learn 1.8.0,
  RandomForestClassifier does accept max_samples, and BaggingClassifier takes estimator
  rather than base_estimator. Check the release before choosing either route.
- Sequential bootstrap [c04 4.5.1]: the first draw is uniform. Before each later draw, score
  every candidate label by its average uniqueness if it were added to the drawn set. On each
  of its bars the score is one over one plus the number of drawn labels covering that bar,
  averaged over the candidate's span. Normalise the scores and draw. Repeats stay possible
  but less likely, so the sample is closer to IID. The draw count defaults to the number of
  labels. `next_draw_probs` computes the scores.
- Worked example [c04 4.5.3]: three labels span returns r(0,3), r(2,4) and r(4,6), which
  cover bars 1 to 3, 3 to 4 and 5 to 6. If label 2 is drawn first, the next-draw probabilities
  for labels 1, 2 and 3 are 5/14, 3/14 and 6/14. The drawn label is least likely to repeat,
  and the label sharing no bars with it is most likely (checked). Read the labels' names as
  return spans. The bar-count reading does not reproduce these values.
- Check: with nothing drawn, `next_draw_probs` gives 1/3 for each label (uniform first draw).
- Monte Carlo [c04 4.5.4]: the book runs 1e6 iterations with 10 labels, 100 bars and a horizon limit. In the printed generator that limit is excluded from the random increment and labels sharing a start bar overwrite each other, so fewer than 10 labels can survive. The text gives spans up
  to 5. It reports about 6 hours on 24 cores against about 6 days serially. Its Figure 4.2 has
  medians near 0.6 (standard) and 0.7 (sequential). The text reports medians but tests means,
  so check which statistic the figure shows. My check (`bootstrap_comparison`, 3000 iterations,
  my own span generator): medians 0.589 and 0.671, means 0.580 and 0.666, one-sided Welch
  p about 7e-241. The direction matches. This is not a reproduction of the book's figure.

## Sample weights and return attribution (chapter 4.6)

- Weight of label i = the absolute value of the sum over its span of the attributed return r_t / c_t,
  where c_t is the concurrency at bar t. The weights are rescaled so they sum to the number of
  labels, because libraries default to weight 1 [c04 4.6]. `attributed_weights` implements this:
  the sign stays inside the sum and the absolute value is taken of the sum. Its sum check and the
  two-label check both pass.
- The extract drops the absolute-value bars. The prose asks for the absolute log returns that can be
  attributed to a label, and the extracted formula shows the signed sum over the span, so the absolute
  value is read as applying to that sum. Taking |r_t| / c_t bar by bar is a different weighting. For
  returns +0.01, -0.01, +0.01, -0.01, one label on bars 0 to 3 and one on bar 0, the bar-by-bar form
  gives 1.75 and 0.25, while the sum form gives 1 and 1. The bar-by-bar form is not the book's
  definition. Check the printed formula.
- Neutral class: the rule misbehaves when a class is neutral with small returns. Drop neutral
  labels, or let low-confidence -1 or +1 predictions stand in for them [c04 4.6].

## Time decay (chapter 4.7)

- Markets adapt, so older rows should count less. Decay runs on cumulative average uniqueness,
  not clock time, because clock decay over-penalises redundant observations [c04 4.7].
- The decay factor d(x) is piecewise linear for x in [0, total cumulative uniqueness], with
  d(total) = 1, so the newest row keeps full weight. The parameter c lies in (-1, 1] [c04 4.7]:
  - c = 1: no decay.
  - c in [0, 1): linear decay that equals c at zero cumulative uniqueness and 1 at the newest row, so the oldest row sits slightly above c. Every row keeps
    a positive weight.
  - c = 0: the factor reaches zero at zero cumulative uniqueness, so the oldest row is slightly above zero.
  - c in (-1, 0): the oldest share -c of the total cumulative uniqueness has zero weight.
- The book says c above 1 would give older rows more weight, and notes that this is not always
  practical. Its Figure 4.3 uses c in {1, 0.75, 0.5, 0, -0.25, -0.5}. One place in the text
  writes d[1] = c where d(0) = c is meant, which looks like an index slip.
- `decay_factors` implements the rule. Checks: factor 1 at the newest point for every c, c = 0.5
  gives 0.5 at zero cumulative uniqueness, c = 0 gives 0 there (the oldest row is slightly above these), and c = -0.5 zeroes the oldest half (checked).

## Class weights (chapter 4.8)

- Rare classes need extra weight. Otherwise a classifier maximises accuracy on the common
  labels and treats rare events, such as the book's May 6, 2010 flash crash, as outliers
  [c04 4.8].
- For {-1, 1} labels the book's default is class_weight balanced, which makes the classes count
  equally. For bagged models, balanced_subsample applies the weights to each in-bag sample. For
  meta-labels, balancing directs attention to the rarer true positives [c04 4.8; c06 6.4].
- Class weights that do not sum to the number of rows act like a change in regularisation
  (book). The book cites scikit-learn issue 4324 on class weighting. The text gives no date.

## Fractional differentiation (chapter 5)

- The dilemma [c05 5.2]: prices have memory but are non-stationary; returns are stationary but
  nearly memoryless. Stationarity is necessary, not sufficient, for good ML performance.
  Integer differencing achieves stationarity by erasing memory [c05 5.1].
- Literature [c05 5.3]: almost all financial time-series work uses integer differencing.
  Fractional differencing for prediction goes back to Hosking (1981). The book asks why d = 1
  should be optimal, and whether over-differencing favours the efficient-markets view. It
  poses that as a question. Its count of later papers (a handful, by nine authors) needs a check.
- Conclusion [c05 5.7]: the book contrasts two paradigms, Box-Jenkins (stationary but memoryless returns) and Engle-Granger (memory, but non-stationary log prices made stationary by cointegration). It argues that the fractional approach avoids both trade-offs and needs no cointegration for ML forecasting.
- Operator [c05 5.4]: (1 - B)^d expands as a binomial series with weights (-1)^k times
  binom(d, k). For integer d the series stops after d terms. For real d it never stops.
- Weight recursion [c05 5.4.2]: w_0 = 1 and w_k = -w_(k-1) (d - k + 1) / k. For d = 0 only w_0
  survives (identity). For d = 1 the weights are 1, -1 and zeros (first difference). For
  0 < d < 1 every later weight is negative and lies in (-1, 0). For 1 < d < 2, w_1 < -1 and later
  weights are positive. `ffd_weights` returns the truncated vector; checks confirm [1],
  [1, -1], and both sign rules for d = 0.4 and d = 1.5.
- Sign of the tail [c05 5.4.3]: beyond lag d + 1 the weights keep one sign, set by the parity of
  floor(d). They are negative when floor(d) is even and positive when odd, and they converge to
  zero. Checked numerically for finite lags: for d = 0.4 the weight at lag 4999 is negative
  (-1.8e-6).
- Expanding window [c05 5.5.1]: each value uses all past data, so early values have fewer
  weights. The book controls weight loss with a cut-off set by a tolerance. Its figures use
  tolerances 1 and 0.01. A negative drift remains, because each new observation brings negative
  weights. The text's summation bounds are inconsistent, and its tolerance rule is stated in
  both directions. Read the rule as a cut-off where the lost weight is small.
- Fixed-width window (FFD) [c05 5.5.2, Snippet 5.3; the helpers are getWeights_FFD(d,thres) for the weights and fracDiff_FFD(series,d,thres=1e-5) for the application]: one weight vector for every t, truncated
  where the magnitude falls below the threshold (the book's code default is 1e-5). The output is
  driftless and non-Gaussian, with positive autocorrelation, and it passes the ADF test (the
  book's claims). The first `usable_width` outputs are lost to warm-up. Widths at 1e-5, my check:
  d = 0.2: 3381; d = 0.4: 1457; d = 0.6: 589; d = 0.8: 227; d = 1.0: 1. Smaller d means a longer
  window and more warm-up.
- Check (`ffd`, seeded random walk, 4000 points): correlation with the level is 0.756 for FFD at
  d = 0.4 and 0.015 for the first difference. The FFD output matches a manual dot product, and d = 1
  reproduces the first difference. Forward fill uses only past values, so there is no look-ahead.
- Snippet 5.3 pitfalls [c05 code notes]: (a) warm-up loss makes short samples return little;
  (b) the NaN test reads the raw value while the dot product reads the forward-filled copy, so the
  two can disagree; (c) label slicing on an index with duplicates may take more rows than the
  window (inferred; check); (d) fillna with method ffill and untyped empty Series are deprecated in
  recent pandas; (e) nested Python loops are slow on long series.
- Choosing d [c05 5.6, 5.7]: take the smallest d on a grid in [0, 1] for which FFD of the log-price
  (or of its cumulative sum) passes an ADF test at 5 percent, then use FFD(d) as the feature. The
  minimum d* is 0 if the series is already stationary, below 1 for a unit root, and above 1 for
  explosive behaviour.
- The book's E-mini results [c05 5.6]: the ADF statistic on log-prices is -0.3387 (not stationary)
  and on returns -46.9114. The 95 percent critical value is -2.8623. The ADF crosses that value near
  d = 0.35, where the correlation with the original series is 0.995 (returns: 0.03). Across 87 liquid
  futures the book reports stationarity below d = 0.6 in every case, and no differencing for orange
  juice and live cattle. The table values are absent from the extraction. These numbers are
  dataset specific, so check them before reuse.
- Practical note (mine): ADF results move with the lag and threshold settings, so fix both before
  the search.

## Ensembles (chapter 6)

- Error split [c06 6.2]: for y = f(x) + e with noise variance sigma_e^2, the expected squared error
  is the squared bias plus the variance of the estimate plus the noise variance. Bias comes from
  unrealistic assumptions and causes underfitting. Variance comes from sensitivity to the training
  sample and causes overfitting. Noise is irreducible. An ensemble combines many weak learners of one
  algorithm to cut bias, variance or both.
- Bagging [c06 6.3]: draw N bootstrap samples with replacement, fit one estimator per sample (in
  parallel), average for regression, and take the vote share or mean probability for classification.
  The book notes a scikit-learn out-of-bag accuracy bug (issue 8933). Its workaround is to renumber the
  labels as consecutive integers.
- Variance of the average [c06 6.3.1]: with common variance sigma^2 and mean pairwise correlation rho,
  the variance of the average is sigma^2 (rho + (1 - rho)/N). Bagging gains only while rho is below one.
  As rho nears one, averaging does nothing whatever N. The sequential bootstrap lowers rho.
  `bagged_variance` agrees with simulation within 2 percent at N = 5, 10 and 30 for rho = 0.3 (checked).
  At rho = 0.95 and N = 1000 the variance is 0.95, which is the floor.
- Accuracy [c06 6.3.2]: k classes, N voters, each correct with probability p. The number of correct
  votes X is Binomial(N, p). X > N/2 is a sufficient condition for a correct majority. For a plurality the
  book states a necessary condition, X > N/k. P(X > N/k) exceeds p when p > 1/k and N is large, so bagging
  cannot rescue a classifier with p well below 1/k. The book's sufficient-N threshold is garbled in the
  extraction and is not used here. Checks (`majority_correct_prob`, k = 3): p = 0.40 gives 0.618, 0.844,
  0.975 and 1.000 at N = 10, 50, 200 and 1000. p = 0.30 gives 0.350, 0.316, 0.158 and 0.011. The fall
  below 1/k is slow at small N.
- Redundancy [c06 6.3.3]: overlapping labels make the bootstrap samples nearly identical, so rho is near
  one and bagging does not reduce variance. The book's example: if the label at t spans t to t + 100,
  sample about 1 percent of observations per estimator. Out-of-bag scores are inflated. Use stratified
  k-fold without shuffling, keep k small, and ignore out-of-bag accuracy for financial data.
- Random forest [c06 6.4]: bag decision trees, and add a second source of randomness. Each split considers
  a random subset of features, drawn without replacement, which decorrelates the trees. RF also gives feature
  importance (chapter 8). Unlike bagging, the RF bootstrap size equals the training size, so RF still overfits
  redundant samples. The book's remedies: lower max_features; a large min_weight_fraction_leaf (about 5 percent
  suggested) until out-of-bag accuracy matches k-fold accuracy; bag a decision tree with max_samples set to mean
  uniqueness; bag an RF with bootstrap off and max_samples set to mean uniqueness; or replace the RF bootstrap
  with the sequential bootstrap. The book also suggests PCA-rotated features and balanced_subsample.
- Snippet 6.2 set-ups [c06]: the listing image shows three set-ups with code. (i) A plain RF of 1000 trees with entropy and balanced_subsample.
  (ii) A decision tree with entropy and balanced weights, inside BaggingClassifier with 1000 estimators and max_samples set to mean
  uniqueness (no explicit max_features on the wrapper). (iii) A one-tree RF with entropy, bootstrap off and balanced_subsample, inside the same wrapper with max_features 1.0.
  A sequential bootstrap inside an RF is a prose item with no code. In scikit-learn 1.8.0 the book's base_estimator
  argument is named estimator, and max_features='auto' is rejected by both RandomForestClassifier and
  DecisionTreeClassifier (checked). Use an explicit value such as sqrt.
- Boosting [c06 6.5]: draw a weighted sample; fit one learner; keep it only if its accuracy beats the
  acceptance threshold (50 percent for a binary classifier); raise the weights of misclassified rows and
  lower the rest; repeat until N learners are kept; combine the kept learners with accuracy-based weights.
  AdaBoost is the standard form. Kearns and Valiant (1989) posed the question of whether weak learners can be combined. The book credits Schapire (1990) with showing that the answer is yes.
  Check the book's description against the original paper.
- Bagging versus boosting [c06 6.6]: boosting fits learners in sequence, reweights rows, and reduces both
  bias and variance, but its bias correction can overfit. Bagging targets overfitting and boosting targets
  underfitting. With low signal-to-noise, overfitting is the bigger risk, so the book says bagging is
  generally preferable in finance. Bagging also parallelises.
- Scalability [c06 6.7]: wrap a slow learner (the book uses SVMs) in bagging with tight early stopping. The
  book's example caps SVM iterations near 1e5, where the default is -1 (unlimited). For trees, use depth or a
  minimum leaf weight. Early stopping adds variance to each estimator, and bagging removes it once there are
  enough estimators, giving fast, robust estimates on very large data.

## Exercises (subjects only, from the digests)

- Chapter 4: concurrency against volatility on dollar bars (4.1); serial correlation of the average
  uniqueness series (4.2); random forest out-of-bag accuracy against unshuffled k-fold on low-uniqueness
  data (4.3); an exponential decay in place of the book's decay (4.4); balanced weights on trend-following
  meta-labels (4.5); the final draw and a repeat draw in the worked example (4.6, 4.7).
- Chapter 5: ADF on noise, its cumulative sum and a double difference (5.1); minimum d for expanding and
  fixed-width windows (5.2); the d that maximises a sine-fit R squared (5.3); FFD(FFD(series, d), -d), where
  the book leaves exactness open (5.4); cointegration and normality after the cumulative-sum transform (5.5);
  CUSUM, a triple barrier with symmetric barriers and a five-day vertical barrier, then a bagged tree with
  uniqueness weights (5.6).
- Chapter 6: why bagging samples with replacement, and whether variance reduction survives without it (6.1);
  whether overlap makes bagging overfit or merely ineffective (6.2); a bagged tree against a random forest,
  and how to configure bagging to act like one (6.3); the link between tree count and feature count (6.4);
  out-of-bag against shuffled stratified k-fold accuracy (6.5).

## Known gaps and claims to check

- Figures 4.1 to 4.3, 5.1 to 5.5 and 6.1 to 6.3, and Table 5.1, are captions only. The text extraction lacks Snippets 4.1 to 4.11, 5.1, 5.2, 5.4, 6.1 and 6.2, but their listing images are legible.
- Equation numbers and the radical in the PCA formula are missing from the extraction.
- The book's decay domain and its boundary condition disagree (d[1] against d(0)).
- The book's Monte Carlo statistic (medians against means) and its p-value are not reproduced here.
- The book's scikit-learn issues (4324 and 8933) carry no dates in the chapter text. An older note called
  these bugs 2018, and the chapter text gives no such date. Check the current status of each issue.

## Revision 2026-11-14

Corrected:
- Overlap analogy [c04 4.2]: the nine-tube analogy is kept and now checked against the book text (the blood
  spills into the following nine tubes).
- Non-overlap remedy [c04 4.2]: the book's strong wording is paraphrased as a poor remedy, with the reason it gives.
- Sequential bootstrap [c04 4.5.1]: the word best is kept, now attributed to the book's own ranking.
- Distinct share [c04 4.5]: the exact limit 0.632 and the book's 2/3 approximation are both stated, with
  the finite value 0.651 for I = 10 added.
- Scikit-learn bug dates [c04 4.8, c06 6.3]: the 2018 date is removed. The text cites issues 4324 and
  8933 without dates.
- Neutral-class reason [c04 4.6]: removed the explanation the book does not give.
- Attribution formula [c04 4.6]: the absolute-value and log-return ambiguity is flagged.
- Decay domain [c04 4.7]: the domain (-1, 1] is stated, and the claim about c above 1 now follows the
  book's own caveat. The d[1] index slip is noted.
- Expanding-window tolerance [c05 5.5.1, Figures 5.3 and 5.4]: the 0.01 value is replaced by the figure tolerances
  1 and 0.01. Note that 0.01 is also the literal default in the book's expanding-window code (Snippet 5.2), and the Snippet 5.4 sweep passes 0.01 to the fixed-width helper. The tolerance rule's inconsistency is flagged.
- Random forest max_samples [c04 4.5]: the book's claim is checked against scikit-learn 1.8.0 and marked
  as outdated.
- Snippet 6.2 API [c06 6.4]: base_estimator and max_features='auto' are flagged, and both were checked.
- Monte Carlo statistic [c04 claim list]: the medians-against-means mismatch is recorded.

Added:
- Concurrency, average uniqueness, harmonic identity and the leakage caveat [c04 4.3, 4.4, claims].
- Sequential bootstrap procedure, worked example and first-draw check [c04 4.5.1, 4.5.3].
- Monte Carlo design, timings and my own comparison [c04 4.5.4].
- Attribution, time-decay parameter table and class-weight details [c04 4.6 to 4.8].
- Fractional differentiation: operator, recursion, sign rules, expanding and fixed-width windows, widths,
  Snippet 5.3 pitfalls, choice of d and the chapter 5 dataset numbers [c05 5.1 to 5.7, code notes].
- Ensembles: error split, bagging, variance and accuracy checks, redundancy example, random forest remedies,
  Snippet 6.2 set-ups, boosting steps, bagging versus boosting and scalability values [c06 6.2 to 6.7].
- Chapter 5 conclusion [c05 5.7] and the Kearns and Valiant question on combining weak learners [c06 6.5].
- Exercise subjects for chapters 4 to 6 and the known-gaps list.
- Script: `scripts/labels_weights_sketches.py` (concurrency_and_uniqueness, next_draw_probs,
  bootstrap_comparison, attributed_weights, decay_factors, ffd_weights, ffd, usable_width,
  bagged_variance, majority_correct_prob). Its checks pass under `python -I -X utf8`.

Fix round 1 (2026-11-14, adversarial defects):
- Attribution formula [c04 4.6]: the weight is the absolute value of the signed sum of r_t / c_t over the span, not the sum of |r_t| / c_t. The earlier definition in this file and in the script was wrong. The script and the scratch sketch full/code/c04_3.py now both reproduce the two-label case with weights 1 and 1.
- `attributed_weights` raises ValueError when every weight is zero. It previously returned NaN.

Fix round 2 (2026-11-14, adversarial defects):
- Snippet 5.3 naming gap [c05 5.5.2]: the two helpers are named as they appear in the extracted text, getWeights_FFD(d,thres) and fracDiff_FFD(series,d,thres=1e-5), so each raw block can be matched by name. The fixed-width entry above now carries the names. The book text is unchanged.
