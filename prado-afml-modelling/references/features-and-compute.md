# Structural-break, entropy, microstructure features, and compute (chapters 17 to 22)

Own wording. Radicals and some fractions were lost in the extraction; reconstructions are
flagged. These are feature ideas: a feature still has to pass the gates in SKILL.md.
Revised 2026-11-14 from the full-read digests c17 to c22; the index and front matter were
checked for structure only, and the chapter lists give the references.

## Structural breaks (17)
- Two families: CUSUM tests (do cumulative forecast errors drift away from white noise?) and
  explosiveness tests (growth or collapse that a random walk or stationary process cannot
  sustain). The book notes that a single-bubble test can miss a bubble-burst-bubble cycle
  that looks stationary. [c17 17.2, 17.4]
- Brown-Durbin-Evans on recursive residuals: fit least squares on the first k+1, k+2, ...
  observations. The residual at t is the prediction error from coefficients fit before t,
  scaled by sqrt(1 + x'(X'X)^-1 x); cumulate the standardised residuals. Results depend on the
  starting point k. The text's index range gives t-k terms, while its null uses t-k-1; check
  against Brown, Durbin and Evans (1975). [c17 17.3.1, claim 1]
- Chu-Stinchcombe-White on log levels (no regressors): S_{n,t} = (y_t - y_n) / (sigma_t sqrt(t-n)),
  with sigma_t from squared increments; critical value b + log(t-n); supremum over reference points n.
  CORRECTED: the book's b = 4.6 (attributed to Homm and Breitung 2012). Our rerun of the Monte Carlo
  under the chapter's normalisation (Gaussian random walk, 180,000 null tests) gives a 95th
  percentile of about 1.69, and 4.6 rejected none of them. Do not use 4.6 until the normalisation
  is confirmed against the original papers. [c17 17.3.2, claim 2; own c17_1]
- Chow-type Dickey-Fuller (SDFC): regress the first difference on the lagged level times a
  post-break dummy; t-ratio; supremum over break fractions in [tau0, 1 - tau0]. One break, and the
  bubble runs to the sample end. The text writes the alternative as delta > 1; with rho = 1 + delta
  explosiveness is delta > 0, so the printed bound is probably a typo. [c17 17.4.1, claim 3]
- SADF (Phillips, Wu and Yu 2011): for each end point t, run ADF regressions from every start t0 in
  [1, t - tau] and keep the supremum of the lagged-level t-ratio. Standard ADF is the case tau = t - 1.
  Use log prices. Options: constant, constant plus trend, constant plus quadratic trend, and lags.
  It is computed at every end point (SDFC only at T). It is a maximum, so it is sensitive to sampling
  and timestamps. The chapter gives no critical values: simulate them for your own sample. [c17 17.4.2]
- Zero-lag state classes on log prices: beta < 0 steady, with half-life -ln 2 / ln(1 + beta) (beta = -0.1
  gives 6.58 steps, checked); beta = 0 unit root; beta > 0 explosive, with the threshold at -alpha/beta.
  The flattened text shows no clear sign there; an iteration of the recursion supports the minus.
  [c17 17.4.2.3, claim 7]
- Cost: the number of ADF regressions grows with the square of sample length. One ADF estimate with
  (T, N) = (356,631, 3) costs 11,412,245 FLOPs (matched). One SADF update costs about 2.03 TFLOPs,
  matched only with tau = 1000 (an inference, the book does not state tau). The full series costs about
  242 PFLOPs, matched only when the summand is g(N, t, tau) rather than the printed g(N, T, tau), so the
  printed form is treated as a typo. [c17 17.4.2.2, claims 5 and 6]
- Quantile and conditional ADF: for end point t, Q_{t,q} is the q-quantile of the ADF values over start
  points, and the dispersion is Q_{t,q+v} - Q_{t,q-v} with 0 < v <= min(q, 1-q) (book example q = 0.95,
  v = 0.025). SADF is the case q = 1. CADF averages the ADF values above the q-quantile, so CADF <= SADF.
  The gap (SADF - CADF) over its dispersion is the book's outlier flag. Its figure-based readings cannot
  be checked here. [c17 17.4.2.4, 17.4.2.5, claim 10]
- Sub/super-martingale tests: null beta = 0, absolute value. Four fits: SM-Poly1 (level, polynomial in t
  and t^2), SM-Poly2 (log level), SM-Exp (log-linear in t) and SM-Power (log-linear in log t). SMT_t is the
  supremum over start t0 of |beta-hat| / (se * (t - t0)^phi), phi in [0, 1]. phi = 0.5 offsets the length
  bias; lower phi favours long-run trends and higher phi favours short bubbles. The book suggests several
  phi values as separate features. Its exponential linearisation is exact only for multiplicative noise,
  and the text uses one symbol for both errors (check). [c17 17.4.3, claim 13]
- Pitfalls: the t-ratio is not normal under a unit root, and critical values must come from simulation.
  Book snippets 17.1 to 17.4 are captions in the extract but readable in the images. The printed code needs a single-column DataFrame for logP, defines getYX (the prose says getXY) which returns y then x, treats 'nc' as no constant column and any other unknown string as constant, compares a None running maximum with numbers (works in Python 2, fails in Python 3), returns the coefficients and their covariance from the normal equations with an explicit inverse, and keys its output gsadf.
- Own sketch (SADF inner loop, constant only; run with python -I -X utf8, passes):

```python
import numpy as np
def adf_t(y):
    dy = np.diff(y); ylag = y[:-1]
    X = np.column_stack([np.ones_like(ylag), ylag])
    beta, *_ = np.linalg.lstsq(X, dy, rcond=None)
    resid = dy - X @ beta
    se = np.sqrt(resid @ resid / (len(dy) - 2) * np.linalg.inv(X.T @ X)[1, 1])
    return beta[1] / se
def sadf_last(logp, tau):
    t = len(logp) - 1
    return max(adf_t(logp[t0:]) for t0 in range(0, t - tau + 1))
```

## Entropy (18)
- Shannon: H = -sum p log2 p, with bounds 0 and log2 |A|; redundancy 1 - H/log2 |A|. Rare outcomes carry
  more information. Mutual information = H(X) + H(Y) - H(X,Y); for a bivariate normal pair it is
  -(1/2) ln(1 - rho^2) in nats. [c18 18.2]
- Plug-in: H_hat = -(1/w) sum p_hat log2 p_hat over overlapping length-w words (the printed Snippet 18.1 stops one position early, drops the last complete word and divides by the length minus w). It is the maximum
  likelihood estimate for fixed w as n grows, and n must be much larger than w. Sparse dictionaries read
  low: our check gave 1.000 bit at n = 200,000 but 0.866 at n = 200 with w = 8. [c18 18.3]
- Lempel-Ziv (Kontoyiannis): L_i^n is one plus the longest match, inside the window, between the substring
  at i and earlier text. The estimate is the reciprocal of the average of L_i^n / log2 n. Sliding window
  (n fixed, k centred positions) or expanding window (n = i, even length N, n = N/2). Modified forms average
  log2 n / L and drop the Doeblin condition (the printed Snippet 18.4 uses log2 of the window size plus one, or of i plus one, and its redundancy divides by log2 of the message length, not the alphabet size). The book's window rule N about n + (log2 n)^2 is an order
  statement and was not checked; the example N = 256 gives n about 198 and k about 58 (arithmetic checked).
  [c18 18.4]
- Caveats: the estimator is a limit, so a short message can repeat; a symmetric window drops the first bit
  when the length is odd; irregular runs at the end can be ignored. Our check on 2,000 fair bits gave 1.025
  (sliding), 0.934 (Kontoyiannis form) and 0.892 (expanding), so short samples scatter both ways; the earlier
  note of a systematic low bias is replaced by these numbers. [c18 18.4, claims 3 and 4]
- Encodings (the chapter recommends encoding fractionally differentiated series to keep memory). Binary:
  sign of the return, zeros dropped; it suits price bars with symmetric horizontal barriers, while time bars
  lose information when returns are heteroscedastic, and activity-clock bars regularise |r|. Quantile:
  in-sample bins, near-uniform letters, higher readings (our check: 10 quantile letters carry exactly log2 10 = 3.32
  bits, and sigma encoding of N(0,1) with sigma = 1 gives 2.11 bits). Sigma: fixed
  step, uneven letter use, lower readings, and rare letters may spike readings
  (untested). [c18 18.5]
- Gaussian benchmark: H = (1/2) ln(2 pi e sigma^2) in nats. Standard normal: 1.4189 nats, which is 2.0471 bits.
  The book's figure of about 1.42 is in nats, although section 18.2 uses bits. Entropy-implied volatility
  sigma_H = exp(H - 1/2) / sqrt(2 pi) is also in nats (checked). [c18 18.6, claims 1 and 2]
- CORRECTED: the book says alphabets of at least 10 letters recover the true entropy, attributed to its
  Snippet 18.4 (a Gao et al. variant). Our test of the prose's sliding estimator (N = 100, n = 64, 200
  replications) read 2.54 bits for K = 10 (true 3.32), 2.22 for K = 7 (2.81), 1.89 for K = 5 (2.32) and 0.99
  for K = 2 (1.00). Snippet 18.4 is readable in the image, but as printed its else branch pairs with the non-string test, so a string message with window None fails and the expanding case and demo cannot run (Python 2 only, numpy not imported in the listing). Its docstring names the Kontoyiannis 2013 centred-window version, not a Gao et al. variant. The claim stays unresolved for that variant.
  [c18 18.6, claim 5]
- Generalised mean: M_q[x, p] = (sum p_i x_i^q)^(1/q). Effective number N_q[p] = 1 / M_{q-1}[p, p] for q != 1
  equals k for k equal weights, falls as q rises, and tends to exp(H) as q goes to 1. Shannon entropy is the
  log of the effective number of items, a diversity measure. Verified for positive weights; zero-weight entries carry no weight and are dropped before the mean. [c18 18.7, claim 10]
- Market efficiency: redundancy allows compression, and the book asserts that bubbles form in compressed,
  low-entropy markets. Asserted, not tested. [c18 18.8.1, claim 16]
- Maximum-entropy argument (Fiedor 2014): reported without evidence in the chapter. [c18 18.8.2, claim 15]
- Portfolio concentration (Meucci): risk shares theta_i = f_i^2 Lambda_ii / (sum over components), with f = W'
  omega from the covariance eigen-decomposition. Concentration H = 1 - (1/N) exp(entropy of theta): 0 for
  equal shares and 1 - 1/N for one-hot shares (checked). The book's sum index is inconsistent. [c18 18.8.3, claim 11]
- Microstructure adverse selection: PIN = alpha mu / (alpha mu + 2 epsilon); on a volume clock, E|2 v_B - 1| with
  v_B = V_B / V is the book's PIN approximation (check against Easley et al. 2012). Persistent imbalance is necessary but
  not sufficient for adverse selection. Procedure: quantise buy fractions into q sets, form a symbol message,
  estimate its Lempel-Ziv entropy, and use the cumulative distribution of that entropy over bars as the feature.
  [c18 18.8.4, claims 13 and 14]
- Exercise 18.5 weights: the printed 1 - i/55 for i = 1 to 10 sum to 9. (11 - i)/55 sums to 1, which is a
  guess; check the book. [c18 claim 12]
- Bibliography cautions: Easley, Lopez de Prado and O'Hara (2012a) prints pages 1547 to 1493, which cannot be
  right; Gao et al. (2008) prints one co-author's surname with a spelling that is probably wrong (Bienenstock is likely); the legacy Python
  entropy link may no longer resolve. [c18 claims 19 and 21]

## Microstructure (19)
- Tick rule: +1 if the price rose, -1 if it fell, the previous sign if unchanged, first sign +1. Our iid-sign
  simulation gave 0.672 accuracy, so accuracy depends on the data; the book's accuracy claim is not checked.
  [c19 19.3.1, claim 12]
- Roll: observed price = efficient mid + c times an iid aggressor sign. The lag-1 autocovariance of price
  changes equals -c^2, so c = sqrt(max(0, -cov)), and the efficient-price noise variance is var(changes) +
  2 cov. Our simulation recovered c = 0.0503 against 0.05 with the root (0.0025 without it). The printed root
  is c = sqrt(max(0, -cov)) (EPUB formula markup, checked 2026-11-15). [c19 19.3.2, claim 1]
- High-low volatility (Parkinson): E[(ln H/L)^2] = 4 ln 2 sigma^2, so variance = mean squared log range /
  (4 ln 2); E[ln(H/L)] = sqrt(8/pi) sigma, so sigma = mean log range * sqrt(pi/8). Our simulations gave about
  0.999 with a continuity shift and about 1.2 percent low without it. [c19 19.3.3, claim 2]
- Corwin-Schultz: S = 2 (e^alpha - 1) / (1 + e^alpha). Alpha comes from beta (window average of two-bar
  squared log ranges), gamma (squared log range of the two-bar high and low) and the constant (3 - 2 sqrt 2). Printed form (EPUB formula markup, checked 2026-11-15): alpha = (sqrt(2 beta) - sqrt(beta)) / (3 - 2 sqrt 2) - sqrt(gamma / (3 - 2 sqrt 2)).
  Negative alpha is set to zero, and volatility falls out as a by-product. Not checked against the 2012 paper. Printed Snippets 19.1 and 19.2 (images): the sample length defaults to 1 (no averaging), the output has Spread and Start_Time columns, a comment says the spread is negative exactly when alpha is although alpha is clamped first, and the rolling calls use pandas.stats.moments, removed from pandas.
  [c19 19.3.4, claim 3]
- Kyle: price = constant + lambda times signed flow. Equilibrium lambda = sqrt(Sigma0) / (2 sigma_u); the
  informed demand slope is 1/(2 lambda) = sigma_u / sqrt(Sigma0); the informed expected profit is
  sqrt(Sigma0) sigma_u / 2. Our simulation matched the slope (0.50001 against 0.5) and the profit (1.9993
  against 2.0). The printed roots match (EPUB formula markup, checked 2026-11-15). Estimate by regressing price changes on signed volume. [c19 19.4.1, claim 4]
- Amihud: regress the change in log bar-close on dollar volume. The printed form has no absolute-value bars,
  which Amihud's original measure uses (check). Hasbrouck: Bayesian regression on signed dollar volume with a
  Gibbs sampler; lambda approximates the effective cost of trading. Stochastic sampling can replace fixed
  five-minute bars. [c19 19.4.2, 19.4.3, claim 5]
- PIN (sequential trade): PIN = alpha mu / (alpha mu + 2 epsilon), estimated by maximum likelihood on a Poisson
  mixture of buy and sell counts. VPIN on volume bars of size V: the sum of absolute buy-sell imbalances over n
  bars divided by n V; the absolute-value version approximates alpha mu (the printed one lacks the bars, check).
  Andersen and Bondarenko (2013) find VPIN a poor linear predictor of volatility; the book's argument that linear
  regression is the wrong test is opinion. [c19 19.5, claims 6 to 8 and 14]
- Non-theory features (19.6): round-size trade frequency (the book's ratios, for example 2.9 for size 10 against
  9, come from Easley et al. 2016 and are not checked); cancellation and order-type rates (Eisler et al. 2012;
  quote stuffers, quote danglers, liquidity squeezers, pack hunters); volume concentrated in the first seconds
  of each minute (TWAP-like; a null model is needed before claiming algorithms); options trades (Muravyev et al.
  2013; Cremers and Weinbaum 2010 cite about 50 bp a week, not checked); first-order serial correlation of signed
  volume (Toth et al. 2011, mostly order splitting over hours). [c19 19.6, claims 9 to 11]
- Microstructural information (19.7, the author's proposal): feature rows at market-maker decision points; label 1
  if the decision made money; out-of-sample cross-entropy loss L; kernel density of recent negative losses; score =
  F(-L). Our reading: near 1 for a low recent loss, near 0 for a high one, which signals adverse selection. The book
  illustrates it with the 6 May 2010 crash. Not an established result. [c19 19.7, claims 15 and 16]
- Pitfalls: book snippets 19.1 and 19.2 (Corwin-Schultz and its volatility) are legible in the listing images (see the pitfalls above), and Figures 19.1 to 19.3 are
  captions only.

## Compute (20)
- Vectorise first: one operation over whole arrays replaces explicit loops. [c20 20.2]
- Python threads: under CPython's global interpreter lock only one thread runs Python bytecode at a time, so
  CPU-bound work uses processes. The book's wording that threads are limited to one per processor is loose; check for the version
  in use. [c20 20.3, claim 1]
- Atoms are indivisible tasks; a molecule is a sequential batch of atoms for one callback; parallelism is applied
  to molecules. [c20 20.4]
- Linear partition: equal-size subsets, count = min(processors, atoms), N + 1 boundaries. Weak when costs are
  uneven (nested loops, misaligned covariances, SADF): use more molecules than processors and put heavy ones first.
  Our check: 20 atoms in 6 parts give sizes 4, 4, 3, 3, 3, 3. [c20 20.4.1]
- Nested (lower-triangular) partition for atoms (i, j) with j <= i <= N, total N(N+1)/2. The cumulative count through
  row r is r(r+1)/2, so boundary m is r_m = (-1 + sqrt(1 + 4 m N(N+1)/M)) / 2, rounded to a row. Our check (N = 30,
  M = 6): boundaries 0, 12, 17, 21, 24, 27, 30 with loads 78, 75, 78, 69, 78, 87 against an ideal 77.5. The printed Snippet 20.6 runs the recurrence on unrounded values and rounds once, after the loop. Our simulation of that printed logic (N = 2 to 80, M = 2 to 12, 869 cases) gives a last boundary equal to N in every case, a worst load deviation of 64.91 atoms, and 83 cases with an empty part, so check part sizes. A variant that rounds each step and feeds the rounded value forward (our variant, not the printed code) leaves the last boundary off N in 225 cases: 136 short and 89 over under Python's round, with M not capped.
  [c20 20.4.2, claim 6]
- Engine mpPandasObj (flattened in the extract): func, pdObj, numThreads (default 24), mpBatches (default 1), linMols
  (default True), then keyword arguments; it returns the molecule outputs stitched together and sorted by index. Its
  body uses xrange (absent in Python 3) and DataFrame.append (removed in pandas 2.0), so use pd.concat. numThreads = 1
  is the debugging path; Heisenbugs are the main hazard. [c20 20.5.1]
- Batches: more molecules than processors evens out uneven costs. The book's example that the run takes about half as long is
  idealised; 100 balanced molecules give a makespan ratio near 0.55 against the 10-molecule split. Check against
  real timings. [c20 20.5.1, claim 4]
- Mechanics: an unordered parallel map with a progress report; expandCall turns a job dictionary into a call; output
  reduction on the fly (redux, reduxArgs, reduxInPlace) saves memory. Our check: histograms summed from four workers
  equal the direct histogram. Pickling: the book says bound methods cannot be pickled, but a bound method of a
  picklable instance round-tripped on CPython 3.12 in our test, so that restriction may be dated. [c20 20.5.2 to 20.5.5, claim 2]
- Principal components from block files (20.6): eigen-decompose Z'Z, form P = Z times the leading eigenvectors by
  summing block products, loading one block at a time so memory stays bounded. The claim that billion-point problems
  need this is untested. [c20 20.6, claim 9]
- Own sketch of the nested partition (closed form, rounded, last boundary set to N; run with python -I -X utf8, passes):

```python
import numpy as np
def tri_bounds(N, M):
    b = [0]
    for m in range(1, M + 1):
        r = (-1 + np.sqrt(1 + 4 * m * N * (N + 1) / M)) / 2
        b.append(min(N, int(round(r))))
    b[-1] = N
    return b
def loads(b):
    return [(b[k + 1] * (b[k + 1] + 1) - b[k] * (b[k] + 1)) // 2 for k in range(len(b) - 1)]
```

## Brute force and quantum (21)
- Problem: allocate capital across N assets over H horizons. A trajectory is an N by H matrix of weights whose
  absolute values sum to 1 at each horizon (gross exposure 1). The score is the summed net return over the square root of the
  horizon-summed variance (a Sharpe ratio). Net return is forecast mean times weights, less transaction costs equal to a
  per-asset factor times the square root of the absolute allocation change, measured from a zero start. The printed code (Snippet 21.3) shows both square roots. [c21 21.3, 21.4, claims 11 and 12]
- Non-convex for three stated reasons: returns change with the horizon, costs are discontinuous, and the Sharpe is
  not convex. Reason (1) alone would not make a problem non-convex. [c21 21.4, claim 4]
- Discretisation: K units into N slots give C(K+N-1, N-1) ordered partitions (stars and bars; the book's pigeonhole
  label and its K > N assumption are not needed). Dividing by K gives weights. Each partition gives up to 2^N signed
  vectors, but zeros make sign choices coincide: for K = 6 and N = 3 there are 28 partitions, 224 naive signed vectors
  and 146 distinct ones (counted by hand and checked). [c21 21.5.1, 21.5.2, claims 6 and 7]
- Search: all H-tuples of signed vectors (the H-fold Cartesian power); run time grows quickly in N, K and H. The search
  is global only over the 1/K grid, not the continuous problem, and the book does not size the gap. [c21 21.5.3, claim 3]
- Static comparison: optimise each horizon locally (inverse covariance times mean, rescaled to unit gross exposure), chain the choices, and score that trajectory. Transaction costs are ignored when choosing the weights. The dynamic solution is the full search with the default grid size K equal to the asset count (3 in the example). The printed listings are Python 2 (xrange, print statements). [c21 21.6]
- Quantum: superposition does not let a machine use all candidates at once in a useful way, because a measurement returns
  one outcome. The general unstructured-search speed-up is quadratic (Grover), not exhaustive. The NP-hard definition in
  the text is loose. Check the Rosenberg et al. (2016) annealing study against this exact problem. No claim is made here
  about quantum hardware. [c21 21.2, claims 1, 2 and 9]
- Exercises (book 21.1 to 21.5): prove that the sum of C(N, n) over n = 1 to N is 2^N - 1; generate random matrices of
  size 1000 by 10 at several ranks and link the eigenvalue pattern to Markowitz's curse; time the example for N = 3 and 4;
  identify vectorisable snippets; ask when the global trajectory matches local optima. Snippets 21.1 to 21.7 were checked against their images; the random-matrix generator (21.4) is unseeded, and its rank is exact only when sigma is 0.

## HPC case studies (22; the CIFT project at Lawrence Berkeley National Laboratory)
- Motivation (the authors' account): a regulator's report on the 6 May 2010 Flash Crash took about five months, which the
  text attributes to roughly 20 TB of data. Crash details in the text (a near 10 percent Dow fall, one-cent trades, and an
  Apple print described as an exchange maximum) need checking against regulatory records. [c22 22.1, 22.2, claims 1 and 2]
- Cloud versus HPC: both use commodity CPUs and GPUs; HPC usually keeps storage in a global file system, while cloud
  distributes it. The cost figures differ by source (Magellan: 3 to 7 times; Holzman et al. 2017: about 50 percent more;
  a 2016 National Academies study: 2 to 3 times). The 2010 cloud slowdowns (2 to 10 times, and 53 times for PARATEC) are
  dated. [c22 22.4, claims 14 and 15]
- Methods: MPI between nodes and shared memory inside a node; HDF5 datasets with compression to cut I/O; in situ processing
  (ADIOS, with its ICEE transport) discards irrelevant data before storage. [c22 22.5]
- Self-reported results: ASCII against HDF5 end-to-end gives 20.9 by our arithmetic (the text's 21), which is a different
  metric from the summary's data access speed measure. VPIN on ten years of S&P 500 quotes: serial HDF5 603.98 s, 512 cores
  2.58 s (234 times the serial HDF5 time), and indexing cut the 512-core run from 16.95 s to 4.59 s. The 720-fold VPIN gain
  holds only if the 18-minute baseline covers one contract; otherwise it is about 7.2. The 2.3-times latency claim cannot be
  checked from the printed timings: the text gives no one-times and ten-times pair at one core count. The ratios 1.78
  and 6.57 divide times from different passages (indexing on and off, and a separate HDF5 time), so they are not a
  data-size comparison. [c22 22.6.4, 22.7, claims 4 to 6]
- VPIN calibration (67 months, the 100 most traded futures): median-price volume bars, 200 buckets a day, 30 bars per bucket,
  a one-day support window, a 0.1-day event duration, bulk classification with a Student t with nu = 0.1 (check the value),
  and a CDF threshold of 0.99. False positives fell from 20 to 7 percent. The parameters were chosen on the same contracts,
  so the drop is in-sample selection and needs a held-out test. [c22 22.6.5, claims 7 and 8]
- Peak electricity (LTAP, a white-box model): daily totals as a piecewise linear function of temperature, split into hours
  by a fixed profile. Reproducing the prior year is in-sample by construction. Reported peak-hour reductions are 0.277 and
  0.198 kWh (active group against control) and 0.164 kWh in both years against the LTAP baseline; self-selection is untested.
  [c22 22.6.3, claim 10]
- Natural gas NUFFT (2012 prices): spectral peaks at 366 (daily, a leap year), 732, 52 (weekly) and 527,040 (once a minute)
  cycles. The once-a-minute peak is read as time-weighted-average execution, but timestamp rounding can produce it, so a
  null with timestamps randomised within each minute is needed. [c22 22.6.6, claim 12]
- Supernova pipeline (3.8 percent classifier error; discovery 11 hours after the explosion) and fusion blob detection
  (a few milliseconds per step) are domain results with dates to check. [c22 22.6.1, 22.6.2, claim 11]
- Lessons for this skill: HDF5 plus in-transit reduction for data volume; recursive forecasts feed on their own errors;
  any parameter grid chosen on the full sample needs a held-out test; keep HPC benchmarks dated.

## Revision 2026-11-14
Source: full-read digests c17 to c22. The index (b_01) and front matter (ftoc, f_01 to f_06) were checked for structure only.
- Corrected (c17, claim 2): the Chu-Stinchcombe-White constant 4.6 does not reproduce under the chapter's normalisation
  (95th percentile about 1.69 in our rerun over 180,000 null tests).
- Corrected (c17, claim 3): the Chow-type alternative reads delta > 0 with rho = 1 + delta.
- Corrected (c17, 17.4.2.2, claims 5 and 6): the full-series summand is g(N, t, tau); the SADF update total matches only
  with tau = 1000 (an inference).
- Added (c17, 17.4.2.4, 17.4.2.5, 17.4.3): quantile and conditional ADF definitions, the CADF bound, the SMT specification
  and the phi role; the chapter gives no critical values.
- Added (c17): the SADF inner-loop sketch (own, tested) and the half-life check.
- Corrected (c18, 18.6, claim 1): the Gaussian entropy 1.42 is in nats (2.0471 bits); the entropy-implied volatility is in nats.
- Corrected (c18, 18.6, claim 5): the claim about ten or more letters concerns Snippet 18.4; the prose's sliding estimator reads
  2.54 bits against 3.32 at K = 10, and the Snippet 18.4 variant is unresolved.
- Corrected (c18, 18.4): the Lempel-Ziv match length is one plus the longest match; the earlier low-bias note is replaced by
  measured values.
- Added (c18, 18.7, 18.8.3, 18.8.4): effective-number formulas, Meucci concentration values, PIN and VPIN relations, and
  the adverse-selection procedure.
- Corrected (c18, 18.8.3, claim 11): Meucci concentration is 1 - (1/N) exp(entropy of the shares); the book's sum index is inconsistent.
- Added (c18, exercise 18.5, claims 12, 19 and 21): the weight-sum issue and the bibliography cautions.
- Added (c19): Roll, Parkinson, Corwin-Schultz, Kyle, PIN and VPIN as the chapter states them, with the root and absolute-value
  uncertainties flagged; own simulations confirm the Roll and Parkinson constants and the Kyle equilibrium.
- Added (c19, 19.6, 19.7): non-theory features and microstructural information, labelled as proposals.
- Corrected (c20, 20.4.2, claim 6, 2026-11-15): the printed recurrence is not rounded per step, so it ends at N in every grid
  case tested. The per-step variant leaves N in 225 of 869 cases; the closed form with a fixed last boundary is the tested version.
- Corrected (c20, 20.5.4, claim 2): bound-method pickling was not blocked on CPython 3.12 in our test, so the restriction may be dated.
- Added (c20, 20.5.1 to 20.6): engine arguments, the xrange and DataFrame.append pitfalls, and reduction mechanics.
- Added (c21): integer discretisation, the 224 against 146 sign count, the non-convexity reasons, and the quantum caveat.
- Added (c22): HPC use cases with dated, self-reported figures; the 720-fold, 21-fold and 2.3-times caveats; the in-sample
  VPIN parameter selection; the NUFFT null requirement.
- Kept: statements the digests did not address were left as written.

Fix round 1 (2026-11-14, adversarial defects):
- Effective number (c18, 18.7): zero-weight entries are dropped before the generalised mean. The check sketch (full/code/c18_3.py) returned NaN for them when q was below 1, so the earlier "verified" note covered only positive weights.
- The entropy sparse-sample reading (1.000 bit at n = 200,000 against 0.866 bit at n = 200) is this skill's own check. SKILL.md Step 4 now says so (c18, 18.3).

Fix round 2 (2026-11-14, adversarial defects):
- Nested partitions [c20 20.4.2]: the count is restated under a named rounding rule. Python's round (ties to even) gives 225 of 869 grid cases (N = 2 to 80, M = 2 to 12) with the last boundary not N, that is 136 short and 89 over. The earlier 199 of 836 did not match the grid, and the earlier "short of N" label was wrong because 89 cases overshoot. The closed form ends at N in every case but leaves 93 empty parts. Superseded 2026-11-15: the printed logic gives 83 cases with an empty part, and the 225 figure belongs to the per-step variant.
- Chapter 22 timing [c22 22.6.4]: the 2.3-times claim is restated as not checkable from the printed timings. The 1.78 and 6.57 ratios are not a one-times against ten-times pair, so the earlier "does not match" wording is withdrawn.
