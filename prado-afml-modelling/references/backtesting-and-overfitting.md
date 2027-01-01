# Backtesting, overfitting, synthetic data (chapters 8, 11 to 13; backtest parts)

Own wording. The book's snippets for these chapters are absent from the extraction, so nothing here reproduces book code. Code in this file is mine and was run under `python -I -X utf8`. Bet sizing (chapter 10) and backtest statistics (chapter 14: PSR, DSR, runs, implementation shortfall, classification scores) are in statistics-and-sizing.md. Book typo: for S = 16 blocks the count is C(16, 8) = 12,870, not the 12,780 printed (checked by counting).

## The three laws of backtesting (the book's numbering)

- First law (chapter 8 box): backtests do not do research; feature importance does.
- Second law (chapter 11 box): do not let a backtest steer the research that produced it. If a backtest fails, start again and do not reuse its results to tune.
- Third law (chapter 14 box): every backtest result must be reported with all the trials that produced it, or the false-discovery rate cannot be judged. The trial log below is the input this needs.

## What a backtest is and is not (chapter 11, sections 11.2 to 11.4)

- A backtest is a hypothetical simulation of a rule over past data. It is not an experiment and proves nothing about the future. Legitimate uses: sanity checks on sizing, turnover, cost sensitivity and behaviour under stated scenarios.
- Its job is to discard bad models. Tuning on backtest results is the standard route to a false strategy.
- A flawless backtest is still probably wrong. Only someone who has run very many backtests can build a clean one (the book puts that at tens of thousands), and the repeated testing hides false discoveries.
- Seven sins (the book attributes the list to a 2014 Deutsche Bank white paper; not checked): survivorship (delisted names missing); look-ahead (timestamps, release dates, publication delays, back-fill revisions); storytelling (an explanation written after a random pattern); data snooping (fitting on test data); transaction costs (hard to know without trading); outliers (returns resting on a few events); shorting (borrow cost and availability).
- Further errors the book lists: non-standard performance computation (see statistics-and-sizing.md), hidden risks, looking only at returns, correlation read as causation, an unrepresentative period, no plan for the unexpected, ignoring stop-outs and margin calls, ignoring funding, and practical frictions.

## Reducing overfitting (chapter 11, section 11.5)

- Overfitting here is selection bias across many backtests. Published backtests are the winners, so each is somewhat overfit.
- Model a whole universe or asset class; a mistake found in one security is likely a false discovery. Bag: if bagging hurts, the result leaned on a few observations or outliers. Simulate scenarios, not only the historical path (sections 12.3 and 13).
- Keep a trial log: one row per variant, with its P&L series, written before the run. PBO and the deflated Sharpe ratio need the count.
- Checklist, in the order section 11.5 gives its points (the book does not number them): (1) model whole asset classes or universes, not one security; (2) apply bagging, and treat a bagging collapse as a sign of overfitting to a few observations or outliers; (3) finish all research before the first backtest; (4) record every backtest, so that PBO and the deflated Sharpe ratio can be computed on the final result; (5) simulate scenarios, not only the historical path; (6) if the backtest fails, start over and do not reuse its results (the second law, Snippet 11.1). The timestamp check (each value dated by when it became public) is not one of the 11.5 points. It comes from the timing rules in chapter 2 and is kept here as a separate step (see data-and-labels.md and SKILL.md Step 1).

## Exercise-level traps (chapter 11 exercises, paraphrased)

- Seasonally adjusted employment aligned to the month it describes, not its release: data not available at decision time.
- A signal from closing prices executed at that same close: timing error.
- Two unrelated series with very high correlation (the book's example is 98.51 percent, arcade revenue against computer science doctorates): spurious, not tradable.
- A calendar month found by scanning many months: selection from many trials.
- A monthly ranking on downloaded valuation ratios with striking results: check history (survivorship) and timing (look-ahead).

## Probability of backtest overfitting (CSCV, chapter 11, section 11.6)

- Why standard CV fails here (section 11.6): with overlapping labels, random k-fold puts redundant observations on both sides of a split. A valid validation must test on observations least correlated with training. Walk-forward avoids that leakage but follows one path that is easy to overfit, so some randomisation is needed without letting correlated observations leak across. Testing only the observation right after the training end may not suffice when serial dependence is long-range.
- Input: a T by N matrix of per-period P&L, one column per trial. Rows must be synchronous; trials with different trading frequencies are aligned to a common index. The metric must be computable on sub-samples (for Sharpe, the IID normal assumption must hold on each slice). Sub-samples keep their time order, and randomisation applies to whole blocks, not single observations.
- Steps: (1) split rows into S disjoint, equal, time-ordered blocks (S even; the book uses 16); (2) for every choice of S/2 blocks as training (C(S, S/2) combinations), take the in-sample winner by the metric, compute every trial's out-of-sample metric, and find the winner's relative out-of-sample rank omega, strictly between 0 and 1; (3) logit lambda = ln(omega / (1 - omega)), where zero means the winner sat at the out-of-sample median; (4) PBO = share of combinations with a logit below zero, that is, the probability that the in-sample winner ranks below the out-of-sample median.
- The text does not give the rank's normaliser. My choice: count of out-of-sample values at or below the winner's, divided by N + 1, which keeps omega inside (0, 1).
- PBO judges the selection process over all trials, not one strategy. Blocks are not purged, so leakage at block edges is possible (my observation).
- One PBO value is noisy. My check (40 noise trials, T = 480, S = 16, 20 seeds): mean 0.48, range 0.21 to 0.74. With one trial carrying a real drift of 0.002 per period against noise of 0.01: mean 0.12, range 0.00 to 0.64. Report the spread across seeds, not one number.
- Figures 11.1 and 11.2 (in-sample against out-of-sample Sharpe; PBO from the logit distribution) are images. The text reads Figure 11.1 as a strong, persistent decay; I cannot check that here.

```python
from itertools import combinations
import numpy as np

def sharpe_cols(X):
    return X.mean(0) / (X.std(0, ddof=1) + 1e-12)

def cscv_pbo(M, S=16):
    """M: T x N per-period P&L, one column per trial. S even, T divisible by S."""
    T, N = M.shape
    if S % 2 or T % S:
        raise ValueError("S must be even and divide T")
    blocks = np.split(np.arange(T), S)
    logits = []
    for c in combinations(range(S), S // 2):
        tr = np.concatenate([blocks[i] for i in c])
        te = np.concatenate([blocks[i] for i in range(S) if i not in c])
        best = int(np.argmax(sharpe_cols(M[tr])))
        oos = sharpe_cols(M[te])
        rank = np.sum(oos <= oos[best]) / (N + 1)
        logits.append(np.log(rank / (1 - rank)))
    logits = np.array(logits)
    return float(np.mean(logits < 0)), logits
```

## Walk-forward (chapter 12, sections 12.2 to 12.2.1)

- Advantages: each decision uses only earlier data, so the run is a historical simulation comparable with paper trading. Its history is interpretable, and trailing data keeps the test out of sample when purging is done correctly. The common flaw is a label that starts in training and ends inside the test period (the chapter 3 example). No embargo is needed, because training always precedes testing.
- A fully correct walk-forward test is hard (data sources, microstructure, risk management, performance standards, multiple-testing methods). There is no generic recipe; build the test for the strategy under test.
- Pitfalls: it tests one scenario, the historical path, which is easy to overfit. Results depend on data order: a model fitted to the reversed series often gives a weak walk-forward result, overfitting is equally easy on walk-backward tests, and a disagreement between the two orders is itself a sign of overfitting (the book's illustration is an equity strategy starting in 2007).
- Early decisions use little data. With warm-up t0 out of T, the first half of decisions use on average (T + 3 t0) / 4 observations, a fraction 1/4 + (3/4)(t0/T) of the sample. Own check: T = 1000 and t0 = 100 give 0.3245 by simulation and 0.3250 by the formula. A longer warm-up helps but shortens the test.
- The Sharpe estimate has high variance, so picking the best of many walk-forward variants yields false discoveries. Choosing the better of two warm-ups, or walk-forward over CV, is selection unless every variant is reported.

## Cross-validation as a backtest (chapter 12, section 12.3)

- To stress a strategy, train on all periods except a stress period (for example a crisis) and test on it. Training sets are equal in size, each observation is tested once, there is no warm-up, and the out-of-sample run is the longest possible.
- The output is not historically accurate, because training used later data. Its purpose is to infer future behaviour from several out-of-sample scenarios.
- The book lists as advantages that the result is not tied to one historical sequence and that decisions are comparable across periods. It lists as disadvantages that each run is one path, has no historical interpretation, and that training can come after testing, so purging and embargo are needed. My reconciliation of the two lists: each stress test is one path, and several stress tests give several scenarios.

## Combinatorial purged CV (chapter 12, sections 12.4 to 12.5)

- Design: split T observations into N time-ordered groups without shuffling (groups 1 to N-1 hold floor(T/N) observations; group N takes the remainder). A test set holds k groups. Splits: C(N, k). Training fraction: 1 - k/N. Paths: phi = C(N-1, k-1), which equals (k/N) C(N, k).
- Examples: N = 6, k = 2 gives 15 splits and 5 paths, with each group tested in 5 splits. k = 1 is ordinary CV (one path). k = 2 gives N - 1 paths. Rule of thumb for a target of phi paths: N = phi + 1 with k = 2. For 1000 paths that means N = 1001 and C(1001, 2) = 500,500 fits, so the cost is real. The book says k = 2 is usually enough.
- Procedure (section 12.4.2): partition into N groups; enumerate the splits; purge each training label whose span overlaps a test label's span, and embargo where test samples precede training samples (chapter 7 purged k-fold class); fit and forecast on each split; assemble the paths; compute one Sharpe per path and study the distribution.
- Stitching: the book's two worked paths each take one forecast per group, and every (group, split) forecast is used once. The general rule is not in the text. The convention below meets both conditions and is my own.

```python
from itertools import combinations
from math import comb

def n_paths(N, k):
    return comb(N - 1, k - 1)                      # equals (k / N) * C(N, k)

def path_map(N, k):
    """Map (group, path index) to a split index. Convention (mine, not the book's):
    the j-th time a group is tested is placed on path j."""
    seen = {g: 0 for g in range(N)}
    m = {}
    for s, tg in enumerate(combinations(range(N), k)):
        for g in tg:
            m[(g, seen[g])] = s
            seen[g] += 1
    return m
```

- Why it reduces false discoveries (book argument). Best of I unskilled trials: expected standardised Sharpe about (1 - g) z(1 - 1/I) + g z(1 - 1/(I e)), with g = 0.5772 (Euler-Mascheroni) and z the standard normal quantile; bounded by sqrt(2 ln I) as printed (EPUB formula markup, checked 2026-11-15). My check: I = 10 gives 1.57 against the bound 2.15; I = 100 gives 2.53 against 3.03; I = 1000 gives 3.26 against 3.72.
- Averaging phi paths with mean pairwise correlation rho gives variance of the mean sigma^2 (1 + (phi - 1) rho) / phi, below one path's variance whenever rho < 1. The lower bound sigma^2 / phi needs rho non-negative.
- The variance does not vanish as phi grows. With a fixed positive rho it tends to rho sigma^2 (my check: 0.30 at rho 0.3 and phi 5000); it tends to zero only if the average correlation does. The book's stronger statements (no selection bias; the selected strategy has the highest true Sharpe) need these assumptions and are overstated.
- Without knowing I, the family-wise error rate, the false discovery rate and PBO cannot be determined. A reviewer who asks for CPCV at a fixed N and k exposes undisclosed trials, because the researcher could not have tuned to that design in advance.

## Synthetic data and optimal exit rules (chapter 13)

- Problem: historical simulation of profit-take and stop-loss levels overfits, since two free parameters can target a few outliers. Alternative: fit a process once, simulate paths, and derive levels from the simulated outcomes. Scope (my reading, consistent with the exercises): exits for an open position, not entries.
- Overfit rule (definition 2): the in-sample optimum is overfit when its out-of-sample Sharpe-type ratio is expected to fall below the median over the candidate set, the same notion as PBO. The book attributes negative out-of-sample results under serially dependent P&L to Bailey et al. 2014 (not checked).
- The target E0[P_T] is the level an opportunity is expected to converge to; phi sets the speed. The book sets sigma = 1 without loss of generality and gives no reason. The scale-invariance argument (Sharpe ratios do not change with scale, and the grid is in sigma units) is this file's own reasoning, not the book's.
- Parameter grid (Table 13.1): targets 0, 5, 10, -5, -10 against half-lives 5, 10, 25, 50, 100, giving 25 heat maps.
- Model: discrete Ornstein-Uhlenbeck, P_t = (1 - phi) E + phi P_(t-1) + sigma eps_t, eps_t iid N(0, 1), stationary for phi in (-1, 1). Half-life tau = -ln 2 / ln phi for phi in (0, 1), so phi = 2^(-1/tau). The extracted inverse is garbled, but this pair is consistent with my round trip (tau 5 gives phi 0.8706 and back).
- Position P&L: price minus entry. Exit at the first of profit-take, stop-loss or maximum holding. Only one horizontal barrier can fire, since the stop lies below the profit-take.
- Estimation (equations 13.5 to 13.7): linearise around the target, stack opportunities, and run OLS of deviations on their lag with no intercept; residuals give sigma. The printed sigma formula takes the square root of the covariance (EPUB formula markup, checked 2026-11-15). Earlier own sketch (digest c13, not re-run here): OLS recovered phi within 0.002 on 200,000 steps, while a wrong target (0 instead of 5) biased phi-hat to 0.982 against a true 0.871. The target must be right.
- Algorithm (book): (1) estimate sigma and phi; (2) mesh of stop and take pairs in sigma units, 20 stops from -0.5 to -10 by 20 takes from 0.5 to 10, 400 nodes in the text and in the batch function default (the Snippet 13.1 driver actually passes a 21-point mesh from 0 to 10 for both barriers, 441 nodes including a zero-width barrier; note 3 suggests a third barrier would make a 20 by 20 by 20 mesh); (3) simulate 100,000 paths, maximum holding 100, start price 0 (only the distance to target matters); (4) at each node take the first barrier touched and compute mean over standard deviation of the exit P&L; (5) choose the best pair, the best stop for a fixed take, or the best take within a stop limit.
- Findings (book, figure-based). Target 0: small take with a large stop, Sharpe about 3.2 at half-life 5; the good zone spreads and Sharpe falls as phi approaches 1. Target 5: best take near 6, stops between 4 and 10, Sharpe about 12 at half-life 5, falling to about 9, 2.7, 0.8 and 0.32 at half-lives 10, 25, 50 and 100. Negative targets mirror this, with Sharpe about minus 12 at half-life 5. Near a random walk the surface flattens and optimising becomes an overfitting exercise. The book states, after its zero-equilibrium heat maps (section 13.6.1, Figures 13.1 to 13.5), that performance shows no consistent pattern and so there is no optimal trading rule. Separately, it conjectures a unique optimum for discrete O-U, supported by experiments but unproven, and advises acting as if it holds.
- Own check (scratch run; 20,000 paths, 100-step maximum holding, 20 by 20 mesh, two seeds): target 0, half-life 5 gives maximum Sharpe 3.79 and 3.82, both at stop -9.5 and take 1.5 (the book's 3.2 is lower; check its Figure 13.1). Target 5, half-life 5 gives 12.99 and 13.07 at take 6.0 and stops -5.0 to -5.5. Target 5, half-life 25 gives 2.65 at take 3.5 and stop -10 (book about 2.7). Target 0, half-life 25 gives 0.50, so Sharpe falls with half-life as the book says. A maximum over 400 nodes is biased upward, so the peak is a selection result, not a forecast.
- Runtime depends on hardware and path count; the book's 100,000 paths cost about five times my 20,000-path runs.
- Own caution (not from the text): book the realised price on the step where a barrier is touched, not the barrier level. A discrete step can overshoot, and booking the level would flatter the result. Calibrate per product and re-check across regimes.
- Equation caution: the extracted P&L mean (13.4) does not match the recursion, which gives m (mu - P0)(1 - phi^t) and which a simulation supports. Check the printed equation before reuse.
- Not for entries; not useful when prices are near a random walk; not when O-U fits badly.

## Exercises worth doing (chapters 11 to 13)

- Chapter 11: the five traps above, run as checks on your own data, with a trial log.
- Chapter 12: a momentum rule's walk-forward Sharpe against the reversed series; warm-up sensitivity of a mean-reverting rule; walk-forward against CV; the (N, k) design for 1000 paths from 100,000 forecasts; the referee case with CPCV at N = 100 and k = 2.
- Chapter 13: exit levels under an O-U assumption; O-U fit and Sharpe heat map on E-mini dollar bars; the same for Treasury and crude futures, to test whether execution should be specialised; split-sample comparison of optimal rules; scaling to 100 liquid futures and recalibration frequency; parallelising the mesh with the chapter 20 engine.

## Precision, recall and a base-rate view of false discoveries (a second book's framework)

A second book, Lopez de Prado's Machine Learning for Asset Managers (MLAM), frames selection
bias in terms of a prior base rate among tested strategies, rather than starting from the
Sharpe-ratio distribution directly [MLAM c8]. Split the population of strategies actually
tested into truly skilled (with population share s_T) and truly unskilled (share s_F), and
let theta = s_T / s_F be the odds of testing a skilled strategy at all. If a test has power
(1 - beta) of correctly flagging a skilled strategy and a significance level alpha of
wrongly flagging an unskilled one, then by Bayes's rule the precision of a positive test
result (the probability a flagged strategy really is skilled) is

```
formula_notation:
precision = (1 - beta) * theta / ( (1 - beta) * theta + alpha )
```

A worked numerical illustration in the source material, with a low prior odds of finding a
genuinely skilled strategy among everything actually tried, gives a false discovery rate (one
minus precision) around 86 percent even at conventional power and significance levels: most
positive results, under a realistic low base rate of real skill, are false discoveries, which
is the same conclusion this file's own CSCV/PBO material and the expected-maximum-Sharpe
material above reach by a different route (many trials, not a low base rate, driving false
discoveries). Extending alpha and beta to their familywise versions under K trials gives
alpha_K and beta_K, covered together with Sidak's correction below [MLAM c8].

`[book-only]` -- the Bayes-rule precision formula and the roughly-86-percent false-discovery
illustration above are read from the source material and not independently re-derived or
re-run by a script in this skill.

## Effective number of trials and familywise error rate (MLAM chapter 8)

This section extends this file's existing deflated-Sharpe-ratio material (statistics-and-
sizing.md) and expected-maximum-Sharpe material (above) with MLAM's own procedure for two of
their required inputs: an honest count of effectively independent trials, and the variance of
the trial Sharpe ratios, plus a correction for testing many trials at once [MLAM c8].

### Estimating the effective number of trials with ONC

Counting raw trials run overstates the effective number of independent tests whenever trials
are correlated with each other, for instance because several candidate strategies share a
common risk factor. MLAM's procedure: build a correlation matrix of the trials' own return
series, cluster it with the Optimal Number of Clusters algorithm (ONC,
distance-metrics-and-clustering.md), and use the resulting cluster count as the effective
number of independent trials, E[K] [MLAM c8]. A real example in the source material applies
this to 6,385 actual trials and reports an effective count of 4, illustrating how far the raw
and effective trial counts can diverge when trials are heavily correlated. This is a related
but mechanically different procedure from this skill's own hierarchical-linkage cut described
in clustering-and-structure.md's "Reuse for trials and features" section; see that file for
the distinction.

### Variance across trials

Given the cluster assignment above, MLAM aggregates the per-cluster Sharpe ratios with a
minimum-variance combination within each cluster (rather than a simple average), and
rescales for each cluster's own data frequency before computing the variance across clusters
needed by the deflated Sharpe ratio formula in statistics-and-sizing.md, since different
trials need not share a common annualization frequency [MLAM c8]. `[book-only]` -- the
aggregation and rescaling formulas are read from the text and not independently re-derived by
script here; the worked numerical example below exercises only the downstream deflated-
Sharpe-ratio-style calculation, not this aggregation step itself.

### Sidak's correction and familywise Type I and Type II errors

Running K trials at a per-trial significance level alpha inflates the chance of at least one
false positive across the family of trials to the familywise level

```
formula_notation:
alpha_K = 1 - (1 - alpha)^K
```

Sidak's correction inverts this to find the per-trial alpha that keeps the familywise level at
a chosen target [MLAM c8]:

```
formula_notation:
alpha = 1 - (1 - alpha_K)^(1/K)
```

with the familiar Bonferroni approximation alpha ~= alpha_K / K valid for small alpha_K. The
same familywise logic applies to Type II errors (missing a truly skilled strategy): if a
single trial misses a truly skilled strategy with probability beta, the chance that K
independent repeated trials on the same truly skilled strategy all miss it is beta_K = beta^K,
which falls quickly as K grows, the mirror image of alpha_K rising quickly as K grows [MLAM
c8].

### Worked numerical example (the source material's own, reproduced here)

For an observed non-annualized Sharpe ratio sr = 1.25 / sqrt(250), with sample skew -3, raw
kurtosis 10, T = 1,250 observations, and an effective trial count E[K] = 10, the deflated-
Sharpe-ratio-style z-statistic against a single-trial null (statistics-and-sizing.md's own z
formula), the single-trial significance level, the familywise significance level, what that
familywise level would be if returns were wrongly assumed Gaussian (skew 0, kurtosis 3), and
the Type II analogues against a benchmark Sharpe of 1 / sqrt(250), all reproduce in a closed-
form calculation, independent of any Monte Carlo simulation [MLAM c8]: z about 2.4978, alpha
(K = 1) about 0.0062, alpha_K (E[K] = 10) about 0.0608, alpha_K under the wrongly-Gaussian
assumption about 0.0261 (about 2.3 times smaller than the correct, fat-tailed-adjusted value,
understating the true familywise risk of a false positive), theta about 1.9982, beta about
0.6913, and beta_K about 0.0249. `[script]` -- `scripts/mlam_cluster_denoise_nco.py`,
`_test_ch8_effective_trials_example`, reproduces all six figures from their closed-form
inputs to within the stated tolerances on one run (`python -I -X utf8
scripts/mlam_cluster_denoise_nco.py`). As a closed-form check of already-published inputs and
formulas, not a Monte Carlo draw, this reproduction is exact up to floating-point rounding of
the intermediate quantities, not subject to seed variation.

## Trial reporting and statistics (chapter 14, and chapter 10)

- Deflated and probabilistic Sharpe ratios, runs and drawdown, implementation shortfall, classification scores and bet sizing are in statistics-and-sizing.md. The trial log in this file is what those statistics need as input.

## Revision 2026-11-14

Source: full-read digests OPS/c08, OPS/c10 to OPS/c14. Numbers checked against the extracted text (book.json) or re-run in scratch checks under `python -I -X utf8`.

Corrected:
- OPS/c11, 11.6: PBO counts logits below zero. The earlier file said at or below zero. Ties at exactly zero are not addressed in the digest.
- OPS/c11, 11.6: the rank normaliser is not in the text. The earlier code used a different one; the sketch now uses the count at or below the winner divided by N + 1, and was re-run.
- OPS/c08, 8.2: the book's figure of about 20 iterations is loose. Under independent tests, 20 rounds give a 64 percent chance of a false positive, not a certainty.
- OPS/c11, 11.2: the book puts an expert's experience at tens of thousands of backtests; the earlier file said thousands, which understates it.
- OPS/c12, 12.2.1: the earlier file said walk-backward does no worse. The digest says overfitting is equally easy on either order and that disagreement between the orders is a warning.
- OPS/c12, 12.4.2: the j-th-test stitching rule is my convention; the earlier file presented it as the book's procedure, which does not state a general rule.
- OPS/c12, 12.5: the lower variance bound needs non-negative average correlation, and the variance tends to rho sigma^2, not zero. The book's claims of no selection bias and the highest true Sharpe are overstated.
- OPS/c13, 13.5 and 13.6: near a random walk the digest supports a flattening surface and an overfitting risk. The earlier wording that there is no optimum was not wrong: section 13.6.1 states it for the zero-equilibrium case (restored in fix round 2).
- OPS/c13, 13.6: the positive-target optimum is for target 5 (take near 6); the earlier file did not name the target.
- OPS/c13, 13.5: the printed half-life is tau = -log(2)/log(phi) for phi in (0, 1), and the inversion phi = 2^(-1/tau) follows from it (EPUB formula markup, checked 2026-11-15).
- OPS/c11, 11.3: the 98.51 percent figure is in the book text, for arcade revenue against computer science doctorates.

Added:
- OPS/c08 and OPS/c11: the three laws and the link from the second and third laws to the trial log; the seven sins with attribution; the further error list; the overfitting controls and checklist; the exercise-level traps.
- OPS/c11, 11.6: why standard CV fails for overlapping labels; CSCV inputs and requirements, including time order within sub-samples; the C(S, S/2) count; the PBO definition; the seed spread of PBO (own check); and the Figure 11.1 caveat.
- OPS/c12, 12.2 to 12.3: walk-forward advantages and pitfalls, the warm-up fraction (own check), and the stress-test design with its two lists.
- OPS/c12, 12.4 to 12.5: CPCV design, split and path counts, the (N, k) rule with its fit count, the stitching convention (own), the expected-maximum bound (own check), the variance formula with its limit, and the referee argument.
- OPS/c13: the O-U model and half-life, the overfit-rule definition, the P&L definition, the sigma = 1 argument, the 25-heat-map grid, the estimator, the algorithm, the book's findings with the conjecture status, the own mesh check, the caution on booking the realised price, the equation caution, and the exercises.
- OPS/c10 and OPS/c14: pointers only; bet sizing and backtest statistics belong in statistics-and-sizing.md.

Fix round 1 (2026-11-14, adversarial defects):
- OPS/c11, section 11.5: the checklist now lists the section's own points in the order the text gives them. It had dropped bagging, added a timestamp step that 11.5 does not state, and was labelled as the book's order (c11).
- OPS/c12: the expected-maximum bound's root is printed (EPUB formula markup, checked 2026-11-15); the earlier reconstruction flag is withdrawn.

Fix round 2 (2026-11-14, adversarial defects):
- OPS/c13, 13.6.1 and the Figures 13.1 to 13.25 captions: the book's sentence that performance shows no consistent pattern, indicating that there is no optimal trading rule, is restored beside the O-U conjecture. The round 1 correction that called the earlier wording wrong is withdrawn.
- OPS/c13, 13.5: the book sets sigma = 1 without loss of generality and gives no reason. The scale-invariance argument is this file's own, and the file now says so.

## Revision 2027-01-01

Source: Machine Learning for Asset Managers (MLAM), chapter 8, folded in alongside this
file's existing AFML (chapters 8, 11 to 13) material.
- Added: the precision/recall/theta base-rate framework for false discoveries, as a
  complementary view to this file's existing CSCV/PBO and expected-maximum-Sharpe material.
- Added: the ONC-based effective-number-of-trials procedure (cross-referencing
  distance-metrics-and-clustering.md and clustering-and-structure.md for the mechanism
  distinction against this skill's own hierarchical-linkage cut), the per-cluster
  variance-across-trials aggregation (flagged book-only), Sidak's correction, and the
  familywise Type I/Type II error formulas, with a worked numerical example reproduced in
  closed form in `scripts/mlam_cluster_denoise_nco.py` (`_test_ch8_effective_trials_example`).
