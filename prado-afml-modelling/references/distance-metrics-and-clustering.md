# Distance metrics and optimal number of clusters (MLAM chapters 3 to 4)

Own wording, distilled from Lopez de Prado, Machine Learning for Asset Managers (Cambridge
Elements in Quantitative Finance, 2020), hereafter MLAM. Chapter 3 gives information-theoretic
distance metrics between series; chapter 4 gives the Optimal Number of Clusters (ONC)
algorithm, which clusters a correlation matrix using one of those distances. This pairs with
denoising-and-detoning.md (upstream cleanup of the correlation matrix) and
nested-clustered-optimization.md (a downstream use of ONC for portfolio construction). See
also clustering-and-structure.md, which covers AFML's hierarchical-tree clustering (HRP) and
is a different, earlier clustering method built into this skill.

## Correlation-based distances (review)

AFML's correlation distance d_rho = sqrt(0.5 (1 - rho)) and its absolute-value variant
d_abs_rho = sqrt(1 - abs(rho)) are already in clustering-and-structure.md. MLAM confirms both
are metrics on standardized series (d_rho is a true metric only after z-standardization,
matching clustering-and-structure.md's own caveat) [MLAM c3].

## Information-theoretic distances (new in this skill)

For two discrete or discretized series X and Y, let p(x), p(y) be marginal probabilities and
p(x, y) the joint probability.

- Marginal, joint and conditional entropy: H(X) = -sum p(x) log p(x); H(X, Y) =
  -sum p(x, y) log p(x, y); H(X|Y) = H(X, Y) - H(Y), the entropy of X net of what Y already
  explains [MLAM c3].
- Kullback-Leibler divergence D_KL(p || q) = sum p(x) log(p(x)/q(x)), not symmetric and not a
  metric (no triangle inequality); cross-entropy H(p, q) = H(p) + D_KL(p || q), which is the
  familiar log-loss decomposition: log-loss equals the true entropy plus a penalty for using
  the wrong distribution [MLAM c3].
- Mutual information I(X, Y) = H(X) + H(Y) - H(X, Y) = H(X) - H(X|Y) = H(Y) - H(Y|X), symmetric,
  nonnegative, zero only at independence, and satisfying a grouping/chain property. For a
  bivariate normal pair this reduces to -(1/2) ln(1 - rho^2); features-and-compute.md already
  gives this same closed form independently for its own entropy-feature material, which
  cross-checks MLAM's derivation of it here [MLAM c3].
- Variation of information VI(X, Y) = H(X) + H(Y) - 2 I(X, Y) = H(X|Y) + H(Y|X). Unlike
  correlation or mutual information, VI is a true metric (nonnegative, zero only when X and Y
  generate the same partition of outcomes, symmetric, and triangle-inequality-satisfying), and
  it does not assume linear dependence. Two normalized, bounded variants divide by H(X, Y) or
  by max(H(X), H(Y)); the max(H(X), H(Y)) normalization gives the sharper of the two known
  bounds (Kraskov et al. 2008) [MLAM c3].
- Choosing a bin count for discretizing a continuous series before computing any of the above:
  MLAM gives closed-form optimal bin counts for a single marginal (Hacine-Gharbi et al. 2012)
  and for a joint histogram (Hacine-Gharbi and Ravier 2018), both increasing in the sample size
  and, for the joint count, decreasing in the estimated correlation between the two series
  [MLAM c3]. `[book-only]` -- the two formulas are read from the text and not independently
  re-derived by script here; they only affect the discretization step before VI or mutual
  information is computed, not the closed-form identities above, which are exact once a joint
  histogram exists.
- Distance between two partitions P and P' of the same N items (used to compare two different
  clusterings of the same assets, for instance a true partition against a recovered one): VI[P,
  P'] has the same closed form as VI(X, Y) above, applied to the cluster-label "random
  variables" rather than to continuous data. Its maximum over all possible comparisons is
  bounded by the log of the geometric mean of the two partitions' cluster counts, not by the
  number of items; MLAM's own bound corrects an earlier appendix-level overstatement of this
  (the bound scales with the partitions' cluster counts, not with |D|, the total number of
  items) [MLAM c3]. `[script]` -- `scripts/mlam_cluster_denoise_nco.py`, function
  `variation_of_information`, used as a secondary agreement metric alongside the adjusted Rand
  index in the ONC checks below.

## Optimal Number of Clusters (ONC)

ONC clusters a correlation matrix without the analyst choosing the number of clusters in
advance, unlike a plain k-means run with a single fixed k [MLAM c4]. It has two levels.

Base clustering (one level): build an observation matrix from the correlation matrix, one
column per asset, where column j holds asset j's correlation-distance (d_rho, MLAM's
"distance of distances") to every other asset. Run k-means on that observation matrix for
several candidate k and several random initializations, and for each run compute the
silhouette score of every point. Keep the (k, initialization) pair that maximizes a
t-statistic-like quality score q = E[silhouette] / stdev(silhouette), taken over every point,
not the mean silhouette alone; this rewards both a high average silhouette and a low spread
across points, rather than a clustering that is only good on average but inconsistent
cluster-by-cluster [MLAM c4]. `[script]` -- `scripts/mlam_cluster_denoise_nco.py`,
`cluster_kmeans_base`.

Higher-level (recursive) clustering: after one base-clustering pass, compute each cluster's
own mean silhouette t-statistic. Any cluster whose t-statistic is below the mean over all
clusters is a candidate for re-splitting. Pool every below-average cluster's members, re-run
base clustering on just that pool (recursively, so a pool can itself be split again), and keep
the re-split only if it improves quality; otherwise keep the original clusters [MLAM c4].

Caveat (carried over from the source material, not a new open question): MLAM's own printed
comparison, deciding whether to keep a re-split, computes the "before" quality from only the
clusters being redone, but computes the "after" quality by pooling every cluster post-split,
including clusters that were already above average and were left untouched. Pooling in
already-good clusters on the "after" side but not on the "before" side biases the comparison
toward accepting the re-split, whether or not the re-split itself actually helped the clusters
it touched. A comparison restricted, on both sides, to only the clusters that were redone is
the corrected logic; the two comparisons are both implemented in this skill's own script
(`corrected=True` / `corrected=False`) so the effect of this bias can be measured directly
rather than assumed.

### Verification and measured results

`scripts/mlam_cluster_denoise_nco.py`, function `_test_onc`, checks, on one run:

- Recovery on synthetic block-correlation matrices (four equal blocks of ten assets, intra-block
  correlation 0.6, shuffled by a known random permutation, five random seeds): mean adjusted
  Rand index against the true block assignment was 1.000 across all five seeds (each seed's own
  value was 1.0), the exact cluster count was recovered in 5 of 5 seeds, and mean partition VI
  against the truth was 0.000 nats. These blocks are well separated by design; less separated
  blocks would be expected to show lower agreement, and this check does not by itself establish
  a general recovery rate at weaker separation.
- Accept/reject comparison (eight synthetic cases of random block sizes and correlations,
  printed-logic versus corrected-logic): in this batch of eight cases, the printed logic and
  the corrected logic produced the same number of final clusters in all 8 cases (0 disagreed).
  The biasing mechanism described above is real and reproducible in isolation (the "before"
  and "after" means are computed over different cluster sets by construction), but it did not
  flip the accept/reject decision on any of these particular, reasonably well-separated
  synthetic cases; it should be expected to matter more on borderline cases where a re-split's
  quality gain is small and the pooled-in untouched clusters' quality is high.
- Mutant (an objective that selects the worst silhouette t-statistic instead of the best, on
  the same four-block data): its adjusted Rand index against the truth was far below the
  correct objective's, confirming the recovery check can distinguish a correct implementation
  from a clearly broken one.

## Optional alternative HRP distance: Kendall's tau via a Gaussian copula

This skill's hierarchical risk parity sketch (clustering-and-structure.md) builds its distance
matrix from a Pearson sample correlation. Pearson correlation is the efficient choice under
genuinely Gaussian return innovations, but it is not the only option, and it is not the most
robust one under heavy tails. A separate skill on statistical signal processing for markets
(financial-signal-processing-akansu), in its dependence-measures reference file, gives a
closed-form Gaussian-copula relationship between Kendall's tau and an implied Pearson-style
correlation parameter Omega:

```
formula_notation:
Omega = sin( (pi / 2) * tau_hat )
```

and separately measures, by simulation, that a Kendall's-tau-based dependence test retains
materially more statistical power than a Pearson-correlation-based test under heavy-tailed
(Student-t) innovations, while Pearson's test is itself the more powerful one under genuinely
Gaussian innovations: in that file's own check, Pearson's power exceeded Kendall's by a
standard-error-significant margin under Gaussian innovations (z about 3.1 in its reported run),
while Kendall's power exceeded Pearson's by a larger standard-error-significant margin under
heavy-tailed innovations (z about 5.2). This is a genuine tails-robustness-versus-Gaussian-
efficiency trade-off, not a free upgrade in either direction: using Kendall's tau costs some
efficiency if returns are in fact close to Gaussian, and Pearson correlation costs some
robustness if they are heavy-tailed, which is the more common case for daily financial
returns.

An optional, documented alternative for this skill's HRP distance: estimate pairwise Kendall's
tau directly from returns, map each pairwise tau to an implied correlation Omega via the
formula above, and then apply exactly the same d_rho = sqrt(0.5 (1 - Omega)) distance
conversion already used for the Pearson-based distance in clustering-and-structure.md. Two
caveats apply before using this in place of the default: the elementwise sine transform does
not guarantee the resulting Omega matrix stays positive semi-definite, so a repair step
(clipping negative eigenvalues, or a nearest-correlation-matrix projection) should be checked
before treating it as a metric or inverting it; and this is an additional, clearly labeled
option, not a replacement for the default. This skill's default HRP distance remains the
Pearson-correlation-based d_rho; see financial-signal-processing-akansu's
references/dependence-measures.md for the full derivation and the power-comparison check,
which is not repeated here.

## Revision 2027-01-01

Added (new file): MLAM chapter 3's information-theoretic distance family (entropy, KL
divergence, cross-entropy, mutual information, variation of information and its normalized
variants, the corrected partition-distance bound, and the discretization bin-count formulas as
book-only), and chapter 4's Optimal Number of Clusters algorithm, with its own printed
accept/reject comparison flagged as biased and both the printed and a corrected version
implemented for direct comparison. Added the optional Kendall's-tau-via-Gaussian-copula HRP
distance, cross-referencing financial-signal-processing-akansu's dependence-measures reference
for the derivation and the measured tails-robustness-versus-Gaussian-efficiency trade-off,
without changing this skill's default HRP distance. Script coverage added in
`scripts/mlam_cluster_denoise_nco.py` (`cluster_kmeans_base`, `cluster_kmeans_top`,
`variation_of_information`, `_test_onc`).
