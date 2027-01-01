# Nested clustered optimization, NCO (MLAM chapter 7)

Own wording, distilled from Lopez de Prado, Machine Learning for Asset Managers (Cambridge
Elements in Quantitative Finance, 2020), hereafter MLAM. NCO is a second, complementary
machine-learning-based portfolio construction method alongside AFML's hierarchical risk parity
(HRP, clustering-and-structure.md). Both aim to avoid inverting an ill-conditioned covariance
matrix directly; NCO instead clusters, solves small well-conditioned sub-problems, and
combines, while HRP replaces inversion with a recursive-bisection weight split down a
correlation-distance tree. NCO's clustering step uses the Optimal Number of Clusters (ONC)
algorithm from distance-metrics-and-clustering.md, on a correlation matrix optionally cleaned
up first by denoising-and-detoning.md.

## Why quadratic optimization is fragile here

AFML's condition-number argument for Markowitz's curse (clustering-and-structure.md) already
covers why an ill-conditioned covariance makes its inverse, and therefore any mean-variance or
minimum-variance solution built from that inverse, unstable: small estimation errors in the
covariance get amplified in proportion to the condition number. MLAM adds a structural
instability argument specific to correlated clusters: when one block of highly correlated
assets dominates a covariance matrix's eigenstructure, a small perturbation within that
dominant block propagates into the optimal weights of every other asset, not just the ones in
the perturbed block, because the matrix inverse mixes all rows and columns together. MLAM's
own worked condition-number examples for increasingly correlated block structures (values
around 3, 4, 7 and 251 for successively more concentrated cases) illustrate how quickly this
can get severe [MLAM c7].

## The algorithm

Given a covariance matrix (and optionally expected returns mu), NCO has three steps
[MLAM c7]:

1. Cluster the correlation matrix with ONC (distance-metrics-and-clustering.md), giving a
   partition of assets into clusters.
2. Intracluster step: within each cluster, solve the small optimization problem on that
   cluster's own covariance sub-block (minimum-variance if mu is not used, or the
   unconstrained tangency/maximum-Sharpe weights if mu is given), producing intracluster
   weights. Assets outside a cluster get zero weight in that cluster's column.
3. Intercluster step: form a reduced covariance matrix (and reduced mu, if used) by projecting
   the original covariance through the intracluster weights, cov_reduced = W_intra' Cov
   W_intra, where W_intra's columns are the intracluster weight vectors padded with zeros
   outside their own cluster. Solve the same small optimization problem again on this reduced,
   cluster-sized covariance, giving intercluster weights. The final weights are the
   intracluster weights combined through the intercluster weights: w = W_intra w_inter
   [MLAM c7].

```
formula_notation:
w = W_intra . opt_port( W_intra' Cov W_intra , W_intra' mu )
```

Two exact invariants follow directly from this combination step, independent of what
clustering algorithm produced the partition: feeding it an all-singleton partition (one
cluster per asset) or a single all-in-one-cluster partition both reduce exactly to solving the
plain optimization problem on the full covariance matrix, since the intracluster step is then
either trivial or identical to the full problem and the intercluster step is a no-op. Checked
exactly (to floating-point precision) for both the minimum-variance and the maximum-Sharpe
case. A third, less trivial invariant: if the true covariance matrix is exactly block-diagonal
(zero between-block correlation) and NCO is given the true block assignment as its clusters,
NCO's two-stage result is identical to solving the full, global optimization problem directly,
again to floating-point precision, for both the minimum-variance and the maximum-Sharpe case.
This is a consequence of block-diagonal matrices having block-diagonal inverses. `[script]` --
`scripts/mlam_cluster_denoise_nco.py`, `opt_port`, `nco_from_clusters`, `nco`, checks in
`_test_nco`.

## Verification and measured results

`scripts/mlam_cluster_denoise_nco.py`, function `_test_nco`, checks, on one run:

- The three exact invariants above (all-singleton, all-in-one-cluster, and true-block-diagonal
  with true clusters) all hold to at least 1e-8 absolute error, for both the minimum-variance
  and the maximum-Sharpe case.
- A mutant that feeds the intercluster step the raw, unreduced covariance matrix instead of the
  projected cluster covariance breaks the true-block-diagonal invariant, confirming the check
  is sensitive to that step actually being implemented as described.
- A scaled-down Monte Carlo (60 assets, 6 blocks of 10, intra-block correlation 0.5, 120
  observations per simulated sample so T/N is about 2, 100 simulated samples per case; MLAM's
  own Monte Carlo uses 500 assets and far more simulations, which this check does not attempt
  to match for runtime reasons) compared NCO against a plain, non-clustered Markowitz solve on
  the same simulated samples, against the known true weights:
  - Minimum-variance case: mean weight RMSE against the true weights was 0.0142 for NCO versus
    0.0365 for plain Markowitz (NCO's RMSE about 39 percent of Markowitz's), a difference of
    42.5 standard errors across the 100 simulations, so not attributable to simulation noise
    on this design.
  - Maximum-Sharpe case: mean weight RMSE was 0.0493 for NCO versus 0.1901 for plain Markowitz
    (NCO's RMSE about 26 percent of Markowitz's), a difference of 5.8 standard errors.
  - Risk-contribution concentration (the largest single asset's share of total portfolio
    variance, max_i w_i (Cov w)_i / w' Cov w, evaluated against the true covariance): mean
    values were 0.117 (Markowitz) versus 0.129 (NCO) in the minimum-variance case, and 0.117
    (Markowitz) versus 0.145 (NCO) in the maximum-Sharpe case. On this particular design NCO's
    estimated weights were not less concentrated by this measure than plain Markowitz's, which
    runs counter to an initial expectation that clustering would spread risk contributions more
    evenly; the RMSE advantage for NCO (a closer match to the true weights) and the
    risk-contribution-concentration result are two different properties, and this check reports
    both rather than only the one that favors NCO. Whether this concentration finding
    generalizes past this one synthetic design is open.

An erratum carried over from the source material, relevant if reproducing MLAM's own
experiment rather than this skill's scaled-down version: MLAM's prose describes its Monte
Carlo design as fifty securities in ten blocks, but its own code for the same experiment uses
ten blocks of fifty securities each, five hundred securities in total; the two are not the
same design, and the code (500 securities) is the one that actually produced MLAM's reported
numbers.

## Revision 2027-01-01

Added (new file): NCO's three-step algorithm, the structural-instability argument for
clustered covariances, and the exact combination-step invariants (all-singleton,
all-in-one-cluster, true-block-diagonal). Script coverage added in
`scripts/mlam_cluster_denoise_nco.py` (`opt_port`, `nco_from_clusters`, `nco`, `_test_nco`),
including a mutant check and a scaled-down Monte Carlo comparison against plain Markowitz,
with both RMSE and risk-contribution-concentration reported.
