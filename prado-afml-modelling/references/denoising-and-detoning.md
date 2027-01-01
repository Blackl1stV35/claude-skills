# Denoising and detoning a correlation matrix (MLAM chapter 2)

Own wording, distilled from Lopez de Prado, Machine Learning for Asset Managers (Cambridge
Elements in Quantitative Finance, 2020), hereafter MLAM, to distinguish it from Advances in
Financial Machine Learning (AFML), the first book this skill is built on. MLAM's chapter 2
gives a Marcenko-Pastur-based cleanup of a sample correlation matrix, upstream of clustering
(distance-metrics-and-clustering.md), nested clustered optimization
(nested-clustered-optimization.md) and, per backtesting-and-overfitting.md and
statistics-and-sizing.md, estimating an effective number of independent trials.

## Why an empirical correlation matrix needs cleanup

A sample correlation matrix estimated from T observations of N series carries estimation
noise whenever T is not much larger than N. Random matrix theory gives a closed-form null for
that noise: the eigenvalues of a correlation matrix built from N mutually independent,
identically distributed series converge, as N and T grow with q = T/N fixed, to the
Marcenko-Pastur distribution on [lambda_minus, lambda_plus] [MLAM c2]:

```
formula_notation:
lambda_plus_minus = sigma^2 (1 +/- sqrt(1/q))^2
pdf(lambda) = q / (2 pi sigma^2 lambda) * sqrt((lambda_plus - lambda) (lambda - lambda_minus))   for lambda in [lambda_minus, lambda_plus]
```

Any eigenvalue above lambda_plus is a candidate signal eigenvalue; eigenvalues at or below it
are consistent with pure noise. Fitting sigma^2 by minimizing the sum of squared differences
between this theoretical density and a kernel density estimate of the observed eigenvalues
(a Gaussian-kernel KDE) gives an implied noise variance and an implied cutoff eMax, and the
count of eigenvalues above eMax is the estimated number of signal factors, n_facts0 [MLAM c2].
`[script]` -- `scripts/mlam_cluster_denoise_nco.py`, `mp_pdf`, `fit_kde`, `find_max_eval`.

## Denoising by replacing noise eigenvalues

Given the eigendecomposition of a correlation matrix and a signal cutoff n_facts0, two
denoising methods are given [MLAM c2]:

- Constant residual eigenvalue: keep the top n_facts0 eigenvalues and eigenvectors unchanged,
  set every eigenvalue past the cutoff to their shared mean, reconstruct, then rescale the
  result back to a unit diagonal (divide by the outer product of its own standard deviations,
  i.e. apply the covariance-to-correlation map again). This keeps the trace of the
  reconstructed matrix exactly equal to the trace before the replacement, because replacing a
  set of eigenvalues by their mean leaves their sum unchanged; it also makes every replaced
  (noise) eigenvalue numerically equal to every other one. Checked: both of those hold exactly
  on the pre-rescale matrix, for a planted-signal test case (see below).
- Targeted shrinkage: split the reconstruction into a signal block (the top n_facts0
  eigenpairs) and a residual block (the rest), and shrink only the off-diagonal part of the
  residual block toward zero by a factor alpha in [0, 1], keeping the signal block and the
  residual block's own diagonal untouched:

```
formula_notation:
C_denoised = C_L + alpha * C_R + (1 - alpha) * diag(diag(C_R))
```

  where C_L is the signal-block reconstruction and C_R is the residual-block reconstruction.
  Because C_L + C_R reconstructs the original correlation matrix exactly (the eigenvectors are
  orthonormal), and the combination above only rescales C_R's off-diagonal entries, the
  diagonal of C_denoised equals diag(C_L) + diag(C_R), which equals the original matrix's
  diagonal, for every value of alpha. So targeted shrinkage keeps a unit diagonal by
  construction, for any shrinkage strength; this was checked numerically for alpha in
  {0, 0.3, 1}, confirming it is an identity and not a coincidence of one alpha value.
  `[script]` -- `scripts/mlam_cluster_denoise_nco.py`, `denoised_corr_constant`,
  `denoised_corr_targeted`, check in `_test_denoising`.

## Detoning: removing a market component

A market-wide common factor (the leading eigenvector, associated with the largest eigenvalue)
often dominates a denoised correlation matrix and can mask the cluster structure that
clustering methods are meant to recover. Detoning removes the leading k eigenvector(s) before
clustering, then rescales back to a unit diagonal [MLAM c2]:

```
formula_notation:
C_detoned = cov2corr(C - W_M Lambda_M W_M')
```

where W_M and Lambda_M hold the top k eigenvectors and eigenvalues. Because the remaining
eigenvectors are unaffected (eigh gives an orthonormal basis, and subtracting one eigenpair's
outer product leaves the others as eigenpairs of the residual with unchanged eigenvalues), the
pre-rescale residual is exactly singular: it has exactly k zero eigenvalues. Checked: removing
the leading eigenvector from a denoised matrix leaves a matrix whose smallest eigenvalue is at
machine precision; any condition number computed downstream on a detoned matrix should use
only its nonzero eigenvalues, since the detoned matrix itself is rank-deficient by
construction. The portfolio-space counterpart, mapping a detoned correlation matrix's
eigenvectors back to asset weights for the minimum-variance allocation, is a book-only
reading: `omega* = W+ f*`, where W+ is the pseudo-inverse of the (now singular) detoned
eigenvector matrix and f* holds optimal allocations in eigen-space [MLAM c2]. `[script]` --
`scripts/mlam_cluster_denoise_nco.py`, `detone`, check in `_test_denoising`.

## Verification and measured results

`scripts/mlam_cluster_denoise_nco.py`, function `_test_denoising`, checks, on one run
(`python -I -X utf8 scripts/mlam_cluster_denoise_nco.py`):

- Pure noise (200 series, 2,000 observations, no injected structure): the fitted Marcenko-Pastur
  variance should land near 1 and almost no eigenvalues should clear the cutoff. Measured:
  fitted variance 1.000, 0 eigenvalues above the cutoff.
- A planted-signal case (200 series, 20 true factors, diluted 80/20 with an independent pure-noise
  correlation matrix -- a smaller version of MLAM's own dilution experiment, scaled down for
  runtime): measured n_facts0 recovered is 20, an exact match to the 20 planted factors at this
  dilution. A much heavier dilution (99.5 percent noise, matching the weight MLAM itself uses at
  a larger N and T) pushed the true signal below the cutoff entirely at this smaller N; recovery
  of a diluted signal against the Marcenko-Pastur cutoff is a function of the signal-to-noise
  ratio actually achieved, not of the dilution weight alone, and should be checked against the
  realized top eigenvalues rather than assumed from the weight used for the mix.
- Trace preservation and eigenvalue equalization for the constant-residual method, and unit
  diagonal for the targeted-shrinkage method, hold to floating-point precision, confirming the
  algebraic identities above rather than leaving them as open questions.
- Detoning leaves a matrix singular to floating-point precision, and a condition number
  computed on its nonzero eigenvalues only is finite.
- A mutant that flips the cutoff-comparison direction (counting eigenvalues below the cutoff
  instead of above it) gives a grossly different, clearly wrong factor count on the same data,
  confirming the check can tell a correct cutoff from a broken one.

One erratum carried over from the source material: an earlier read of MLAM's own reported RMSE
improvement figure for denoising versus Ledoit-Wolf shrinkage, in its minimum-variance Monte
Carlo comparison, gave an implausible 0.04 percent; the correct reading of the same printed
ratio (5.27E-02 divided by 9.48E-01) is about 5.56 percent. Use 5.56 percent, not 0.04 percent,
if quoting that comparison.

## Revision 2027-01-01

Added (new file): Marcenko-Pastur cutoff fitting, constant-residual and targeted-shrinkage
denoising, detoning, and the portfolio-space mapping, from MLAM chapter 2. Script coverage
added in `scripts/mlam_cluster_denoise_nco.py` (`_test_denoising`), covering pure-noise and
planted-signal eigenvalue recovery, the trace-preservation and eigenvalue-equalization
invariants of constant-residual denoising, the unit-diagonal invariant of targeted shrinkage,
and the exact-singularity invariant of detoning, each against an independent oracle or an
algebraic identity rather than only a pass/fail Monte Carlo draw.
