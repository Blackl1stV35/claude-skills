# AR(1) eigen-kernel (KLT) and sparse eigenportfolios (ch. 5, Torun, Yilmaz, and Akansu)

Large sample correlation/covariance matrices are fragile; this chapter takes a different tack from chapters 2, 3, and 6 (see `sparse-regularized-portfolios.md`): rather than avoiding or regularizing the eigendecomposition of a correlation matrix, it models financial return correlation as an AR(1) process, which has an exact, closed-form Karhunen-Loeve transform (KLT), and then sparsifies that closed-form eigenvector basis itself (a "subspace" quantization) rather than sparsifying the coefficients the basis produces. The chapter describes this subspace-quantization mechanism as a marked departure from traditional transform coding, which ordinarily quantizes coefficients, not the basis that produces them.

## Notation

`N` is the process length (and matrix dimension); `rho` is the AR(1) correlation coefficient; `k` indexes eigenvalues/eigenvectors from `0` to `N-1`; `omega_k` is a root of the chapter's transcendental equation (below), playing the role of a discrete "frequency" for eigenvector `k`.

## AR(1) process and its Toeplitz autocorrelation

```
formula_notation (eq. 5.1-5.5):
R(m,n) = rho^|m-n|,    0 <= m,n <= N-1
```

the classical symmetric Toeplitz autocorrelation matrix of a (first-order) AR(1) process.

## The closed-form KLT eigenvalues and eigenvectors

```
formula_notation (eq. 5.27, eigenvector):
A_KLT(k,n) = sqrt( 2 / (N + lambda_k) ) * sin( omega_k*(n - (N-1)/2) + (k+1)*pi/2 )
```

```
formula_notation (eq. 5.28, eigenvalue):
lambda_k = (1 - rho^2) / (1 - 2*rho*cos(omega_k) + rho^2)
```

```
formula_notation (eq. 5.29, transcendental equation defining omega_k):
tan(N*omega) = - (1 - rho^2) * sin(omega) / ( cos(omega) - 2*rho + rho^2*cos(omega) )
```

The `omega_k` are the `N` roots of eq. 5.29 in `(0, pi)`; each root plugs into eq. 5.27-5.28 to give one eigenvector/eigenvalue pair of the AR(1) Toeplitz matrix, in closed form, without numerically diagonalizing the matrix directly.

`[script]` -- `scripts/verify_ar1_kernel.py`, checks 1-2, build a direct numerical eigendecomposition of the AR(1) Toeplitz matrix (via `scipy.linalg.eigh`) for `rho` in `{0.3, 0.6, 0.9, -0.5}` at `N=12`, find the roots of eq. 5.29 with a bracketing grid search plus `scipy.optimize.brentq` (a standard, independently-trustworthy root-finder -- not the chapter's own Cauchy-integral-based root-finding routine, see the note below), and confirm the closed-form eigenvalues (eq. 5.28) and sign-aligned eigenvectors (eq. 5.27) agree with the direct eigendecomposition to high precision (max absolute difference on the order of `1e-6` to `1e-13` across the tested `rho` values). Separately, eq. 5.27's own amplitude prefactor `sqrt(2/(N+lambda_k))` is checked directly, BEFORE any renormalization, to confirm it alone already produces a unit-norm eigenvector (renormalizing first would make this specific part of the formula untestable, since renormalizing any nonzero vector always yields unit norm regardless of which prefactor produced it). A mutant that drops the `(1-rho^2)` numerator from eq. 5.28, and a separate mutant that drops the factor of 2 from eq. 5.27's amplitude prefactor, are each confirmed to be rejected by a wide margin at every tested `rho`.

### A note on the chapter's root-finding method (not separately re-verified)

The chapter's own method for finding the roots of eq. 5.29 is a specific fast algorithm (credited to Luck and Stevens, 2002) based on the Cauchy integral theorem, run in `O(N)` time rather than needing an `O(N log N)` or iterative numerical search. `[book-only]` -- this specific fast root-finding routine's own correctness and its claimed complexity are read from the text and are not independently re-verified; this skill's script instead finds the same roots with `scipy.optimize.brentq`, a generic, independently-trustworthy numerical root-finder, and uses those roots to check the closed-form eigenvalue/eigenvector formulas (eq. 5.27-5.28) themselves. This validates the destination formulas, not the chapter's own claimed speed advantage for reaching them.

## Three-step estimation algorithm

The chapter's practical procedure (eq. 5.81-5.82) is: (1) estimate `rho` from data via the lag-1 sample autocorrelation, (2) find the roots `omega_k` of eq. 5.29 using the chosen root-finding method, (3) plug into eq. 5.27-5.28 to get the estimated eigenbasis. `[book-only]` -- the three-step procedure itself is read from the text; this skill's script checks step 3's formulas directly (given `omega_k`, not given estimated `rho`), not the full end-to-end estimation pipeline including step 1's autocorrelation-based `rho` estimator.

## Rate-distortion / subspace quantization (SKLT)

The chapter develops a Lloyd-Max-style rate-distortion quantization scheme (eq. 5.83-5.93) applied not to the transform coefficients (as in standard transform coding) but directly to the eigenvector matrix itself -- quantizing each entry of the AR(1) KLT eigenbasis -- which the chapter calls SKLT (sparse KLT). It also reports that the AR(1) eigenvector loadings empirically follow an arcsine distribution, motivating a particular quantizer design choice.

```
formula_notation (eq. 5.94, subspace-quantization mean-squared error):
sigma_{q,S}^2 = (1/N^2) * sum_k ( phi_k - phihat_k )' * ( phi_k - phihat_k )
```

where `phi_k` is the true (unquantized) eigenvector and `phihat_k` is its quantized approximation.

`[script]` -- `scripts/verify_ar1_kernel.py`, check 3 (`check3_subspace_quantization`), computes eq. 5.94 on a quantized eigenvector matrix (`N=10`, `rho=0.85`, a simple midtread quantizer) at a range of quantizer step sizes and confirms two properties a correct formula must have but a wrong one need not: the MSE is non-increasing as the step shrinks, and it vanishes as the step shrinks toward the eigenvector matrix's own numerical resolution. These two monotonicity/limiting properties give the check real discriminating power; comparing the same formula to itself across two code paths, by contrast, only catches an indexing slip and not whether the formula itself is the right one, so that comparison is kept only as a secondary implementation check, not as the check's main evidence. A mutant that sums absolute rather than squared differences, and a mutant that omits the `1/N^2` normalization factor entirely, are each confirmed to be rejected.

## Empirical application (not re-derivable)

The chapter's NASDAQ-100 eigenportfolio study (eq. 5.101-5.105) and its reported comparison of SKLT against sparse-PCA variants (SPCA, DSPCA, SPC, ST) on a variance-loss-versus-sparsity tradeoff are read from a single dataset and time window in the source chapter. `[book-only]` -- these specific empirical comparisons are not independently reproduced in this skill; they were not re-run on independent data here.

## Relationship to the `prado-afml-modelling` skill

This chapter and that skill's Hierarchical Risk Parity (HRP) material both respond to the same underlying fragility of large-`N` correlation matrices, but with opposite remedies: HRP avoids eigendecomposition of the correlation matrix entirely, using hierarchical clustering instead; this chapter embraces the eigendecomposition (made tractable here by the AR(1) closed form) and then sparsifies the eigenvector basis itself. These are not the same method and are not merged into one treatment here.

## Source and limits summary for this file

See each section's inline `[script]` / `[book-only]` tags above. The script-backed checks are in `scripts/verify_ar1_kernel.py` (2 check functions, 25 individual assertions including negative controls, full run under 2 seconds on the reference environment).
