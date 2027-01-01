# Clustering, covariance conditioning, hierarchical risk parity (chapter 16)

Own wording and sketch. The distance and tree steps here are also the basis for the
this skill's own tree clustering of overlapping trials. Revised
2026-11-14 from the full-read digest of chapter 16 and its appendices 16.A.1 to 16.A.4.

## Why quadratic optimizers misbehave
- Markowitz's curse, as the book puts it: the more correlated the assets, the more
  diversification they need, and the less stable the inverse of the covariance becomes.
  Condition number = largest over smallest eigenvalue magnitude. [c16 D16.1]
  Our one-factor test: condition number of the correlation matrix about 9 at N = 3,
  about 50 at N = 10 and about 409 at N = 30.
- Data need, corrected. The book says a non-singular covariance of size N needs at least
  N(N+1)/2 IID observations (its example: N = 50 needs about five years of daily data).
  That is not a non-singularity condition. A sample covariance from T observations has rank
  at most T - 1, so T of at least N + 1 is required. Checked: N = 50 has rank 49 at T = 50
  and rank 50 at T = 51. N(N+1)/2 counts the distinct entries, so read it as a rough guide
  to how much data the entries need, not as an invertibility bound. Correlations also drift
  over multi-year windows, which is the practical limit. [c16 R16.1, claim 1]
- Cited evidence: naive equal weights beat mean-variance and risk-based optimisers out of
  sample (De Miguel et al. 2009, as cited by the book). Not verified here. [c16 claim 12]
- Dropping return forecasts helps, but the covariance still needs inverting.
- Diagnostic: compute the condition number of the correlation matrix and check T against N.
  Full rank needs T >= N + 1; stable estimates need far more.

## HRP in three stages (chapter 16.4)
Stage 1, tree clustering:
1. Correlation distance d = sqrt(0.5 (1 - corr)). Example with correlations 0.7, 0.2 and
   -0.2 gives 0.3873, 0.6325 and 0.7746 (checked). [c16 D16.2, R16.3]
   Metric caveat: the book calls d a metric. It is one only after z-standardisation, where
   zero distance means correlation one. On raw series it is not: X and 2X + 3 have zero
   distance. Appendix 16.A.1 gives an absolute-correlation version, a metric on classes
   that ignore sign. [c16 R16.4, claim 2]
2. Second-level distance: Euclidean distance between two columns of that matrix, a
   a distance of distances that reflects the whole correlation structure. [c16 D16.2]
3. Merge the closest pair. The new cluster's distance uses the nearest-point rule (single
   linkage: the minimum over members). Repeat. Output: N-1 merges, each with two
   constituents, a height and a size. [c16 D16.3]
   Example: second-level distances 0.5659 (items 1, 2), 0.9747 (1, 3) and 1.1225 (2, 3).
   The first merge is items 1 and 2 at 0.5659; the cluster then joins item 3 at 0.9747
   (checked). [c16 R16.3]
   A tree has N-1 edges, against N(N-1)/2 in the complete graph a correlation matrix implies,
   so weight moves only among peers at each level. [c16 R16.2]
Stage 2, quasi-diagonalisation: start from the last linkage row and replace each cluster by
its two constituents, recursively, keeping their order. Similar items end up adjacent. The
basis does not change. Two blocks of five correlated series stayed contiguous in our test.
[c16 D16.4]
Stage 3, recursive bisection: start with all items at weight 1. Split each subset into halves
(the left half has floor(size / 2) items under Python 2 integer division; the printed Snippet 16.3 halves slice bounds with a single slash and uses xrange, so it fails under Python 3 with a float slice index). For each half, compute the variance of its
inverse-variance portfolio, with weights from the diagonal of its covariance block. Set
alpha = 1 - V_left / (V_left + V_right), multiply left weights by alpha and right weights by
1 - alpha, and repeat on each half until singletons. Weights lie in [0, 1] and sum to 1, and
no matrix is inverted. [c16 D16.5, R16.6]
- Appendix 16.A.2: for a diagonal covariance the minimum-variance fully invested portfolio is
  the inverse-variance portfolio; the two-asset split is V22 / (V11 + V22). The sketch
  reproduces inverse-variance weights exactly in that case. [c16 R16.5]
- Cost: the book gives a logarithmic best case and a linear worst case, with no cost model
  (sequential or parallel). Treat as unverified. [c16 R16.7, claim 9]
- Use for many correlated assets or strategies, short history, or when weights should change
  gently. Less apt when you trust strong return forecasts and have a well conditioned covariance.
- Limits: long-only and fully invested as presented; no expected returns; the order depends on
  the clustering choices; one strategy PnL series must be aligned to its average bet frequency
  before the covariance is formed.
- The book's Snippets 16.1 to 16.3 are legible in the listing images; 16.4 is cropped and 16.5 shows only its opening lines, so nothing is reconstructed from them. The sketch below is our own.

```python
import numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

def hrp(cov, corr):
    D = np.sqrt(0.5 * (1 - corr.values))
    dt = np.sqrt(((D[:, None, :] - D[None, :, :]) ** 2).sum(-1))
    order = list(leaves_list(linkage(squareform(dt, checks=False), "single")))
    w = pd.Series(1.0, index=order); sets = [order]
    var = lambda ix: (lambda c, iv: float(iv @ c @ iv))(
        cov.values[np.ix_(ix, ix)], (lambda d: (1 / d) / (1 / d).sum())(np.diag(cov.values[np.ix_(ix, ix)])))
    while sets:
        sets = [s[i:j] for s in sets if len(s) > 1 for i, j in ((0, len(s) // 2), (len(s) // 2, len(s)))]
        for k in range(0, len(sets), 2):
            a, b = sets[k], sets[k + 1]; al = 1 - var(a) / (var(a) + var(b))
            w[a] *= al; w[b] *= 1 - al
    out = w.sort_index(); out.index = cov.columns[out.index]
    return out / out.sum()
```

## Testing an allocator
- In-sample minimum variance is not out-of-sample minimum variance. Use many random datasets,
  not one history.
- Book design (its Monte Carlo, chapter 16.6): 10 Gaussian series, 520 observations, zero mean,
  10 percent standard deviation, random correlation plus common and specific shocks. Estimate
  on the trailing 260 observations, rebalance every 22, repeat 10,000 times. Out-of-sample
  variance: CLA 0.1157, IVP 0.0928, HRP 0.0671. CLA about 72 percent above HRP and IVP about
  38 percent above HRP (the printed four-digit values give 72.4 and 38.3). [c16 D16.7, R16.8]
- The 31.3 percent Sharpe improvement the book attaches to HRP is the ratio of out-of-sample
  volatilities at equal means. With zero-mean series both Sharpe ratios are zero, so it is a
  volatility ratio, not a Sharpe gain. [c16 claim 6]
- Book's numerical example (16.5): a simulated 10,000 by 10 matrix with correlation condition
  number 150.9, which the text calls not particularly high. Top-five weights: CLA 92.66 percent,
  HRP 62.57 percent, IVP about 10 percent each. In-sample volatility 0.4640 (HRP) and 0.4486 (CLA).
  Not reproducible from the text, because the generator (generateData) is absent. [c16 D16.6, claim 8]
- Our own check, not the book's generator: with a stationary generator and sparse shocks, the
  long-only minimum-variance proxy had lower out-of-sample variance than HRP in most runs. HRP was
  lowest in 0 percent of runs at a shock of one standard deviation and in 7 percent at six. The
  proxy converged in all 480 solves and passed a KKT-style check, so the ranking is not a solver
  fault. The book's ranking did not reproduce on our generator: unresolved, not refuted, and
  dependent on the generator. [c16 claim 7; own sketches c16_1, c16_2]
- Stability test: perturb the covariance eigenvalues and see which allocator moves most.
- Qualitative claims are untested: CLA concentrates on idiosyncratic shocks, IVP ignores
  correlation, and the HRP advantage grows with universe size, number of shocks, correlation and
  rebalancing costs. [c16 R16.9, claim 14]

## Extensions and further research (16.7)
- Alternative distances, linkages, clustering methods and allocation functions are possible. The
  top-down split could reuse the stage-one clusters. Forecast returns, Ledoit-Wolf shrinkage and
  Black-Litterman style views can be added. [c16 D16.8]
- The book suggests the same clustering could replace VAR or VECM regressions. Untested. [c16 claim 13]
- Figure 16.8 (absent) shows a fixed-income correlation matrix of over 2.1 million entries before
  and after clustering.

## Exercises (book 16.1 to 16.5)
- 16.1 Align the PnL series of N strategies to their average bet frequency, compute the covariance,
  identify hierarchical clusters, and plot the clustered correlation matrix.
- 16.2 Compute HRP, CLA and IVP allocations on the clustered covariance from 16.1.
- 16.3 Spectral decomposition, random re-scaling of the eigenvalues, repeat 16.2: which allocation
  is most affected by the re-scaling.
- 16.4 Modify HRP so the allocations sum to zero with each absolute weight at most one.
- 16.5 Suggest a simple way to add expected returns to HRP allocations.

## Appendices, notes and references
- 16.A.1 gives the correlation-based metric (above). 16.A.2 is the inverse-variance case (above).
- 16.A.3 and 16.A.4 reproduce the numerical example and the Monte Carlo (book snippets 16.4 and 16.5).
  The images are cropped: 16.4 shows the inverse-variance helper, the cluster-variance helper and half of the
  quasi-diagonal function; 16.5 shows only the imports and the opening of generateData. The CLA implementation is external (Bailey and Lopez de Prado 2013).
- Note 1: a short version appeared in the Journal of Portfolio Management (2016).
- Citation mismatch: the text cites Calkin and Lopez de Prado [2014a, 2015b], but the reference list
  has two 2014 entries and no 2015 entry. [c16 claim 16]
- Historical claims (risk parity from the 1990s, the 500 billion dollar asset figure) are dated and
  unchecked. Literature claims (Kolanovic et al. 2017; Raffinot 2017) are cited, not verified. [c16 claims 11, 12]

## Reuse for trials and features
- The same correlation distance plus a linkage gives a tree over candidate trials or features.
  Cutting it at a pre-fixed height to count effective independent clusters is this skill's own practical
  rule. It is not a procedure AFML itself states: AFML gives the tree
  construction, not a cut for counting trials.
- A related but mechanically different procedure is quoted in a second book, Lopez de Prado's
  Machine Learning for Asset Managers (MLAM): its chapter 8 estimates an effective number of
  trials for the deflated Sharpe ratio and the familywise error rate by running the Optimal
  Number of Clusters algorithm (ONC, distance-metrics-and-clustering.md) on the trials'
  correlation matrix and counting the resulting clusters. ONC is partitional (k-means plus a
  silhouette-based quality score, with the number of clusters chosen by the algorithm itself),
  not a hierarchical linkage cut at a pre-fixed height, so it is a different mechanism from
  this skill's own rule above, aimed at the same general goal of discounting correlated
  trials; see backtesting-and-overfitting.md for the full effective-trials procedure and a
  worked numerical check. This skill's own fixed-height-cut rule is unchanged by that.
- Also from MLAM: an optional, clearly labeled alternative correlation-distance input for this
  file's own HRP sketch, using Kendall's tau instead of Pearson correlation, is in
  distance-metrics-and-clustering.md; it is a documented option, not a change to the default
  distance used above.
- Also from MLAM chapter 7: nested clustered optimization (NCO), a second, complementary
  ML-based portfolio construction method that also avoids inverting an ill-conditioned
  covariance directly, is in nested-clustered-optimization.md.
- Related within AFML: the book's weighted Kendall tau check of importance against PCA rank, and PCA
  orthogonalization, in purged-cv-and-importance.md.

## Revision 2026-11-14
Source: full-read digest c16 (chapter 16 and appendices 16.A.1 to 16.A.4), checked against the book
text (the N(N+1)/2 sentence) and against our own sketches (HRP, rank, the three-item example).
- Corrected (c16, R16.1, claim 1): the N(N+1)/2 statement is not a non-singularity condition. Full
  rank needs T >= N + 1 (checked at N = 50). The count is now read as an estimation guide.
- Corrected (c16, R16.4, claim 2): the metric claim is limited to standardised series; zero distance
  means correlation one, so X and 2X + 3 have zero distance.
- Added (c16, R16.3, D16.2, D16.3): second-level distances 0.5659, 0.9747 and 1.1225, and the two
  merges, checked. Single linkage can chain items.
- Added (c16, D16.4, D16.5): the quasi-diagonalisation rule, the left half of floor(size / 2) items,
  and the weight bounds.
- Added (c16, R16.5, R16.6): the inverse-variance case (appendix 16.A.2) and the singular covariance case.
- Added (c16, R16.7, claim 9): the complexity statement, flagged as lacking a cost model.
- Added (c16, D16.6, D16.7, R16.8): the book's numerical example and Monte Carlo figures, with the
  reproduction caveat (generator absent).
- Corrected (c16, claim 6): the 31.3 percent figure is a volatility ratio, not a Sharpe gain.
  The book's 72.47 and 38.24 percent figures are consistent with its printed four-digit variances (0.1157, 0.0928, 0.0671) within their rounding. Taking the ratios of the printed values directly gives 72.4 and 38.3 (claim 5). The direction is therefore printed-to-stated, not stated-to-printed.
- Added (own sketches c16_1 and c16_2, claim 7): the book's Monte Carlo ranking did not reproduce on
  our generator; recorded as unresolved.
- Added (c16, D16.8, claim 13): extensions and the untested VAR and VECM suggestion.
- Added (c16, notes and references, claims 11, 12, 16): citation mismatch, dated historical figures,
  and unchecked literature claims.
- Added exercises 16.1 to 16.5. The HRP and rank sketches were run with python -I -X utf8 and all
  checks pass.

Fix round 1 (2026-11-14, adversarial defects):
- The cut-at-a-fixed-height count of effective trials or features is labelled as this skill's own practical rule, not a book procedure.

## Revision 2027-01-01
Source: Machine Learning for Asset Managers (MLAM), chapters 3, 4 and 7, folded in alongside
this file's existing AFML (chapter 16) material.
- Corrected: "not a quoted book procedure" is now scoped to AFML specifically, since MLAM
  chapter 8 does quote a procedure for the same general goal (clustering correlated trials for
  an effective count), built on a different mechanism (ONC, partitional) than this skill's own
  fixed-height hierarchical-linkage cut. The cut itself is unchanged.
- Added: cross-references to distance-metrics-and-clustering.md (ONC, the new distance
  metrics, and the optional Kendall's-tau HRP-distance alternative) and
  nested-clustered-optimization.md (NCO), both new reference files.
