# Statistics, strategy risk, bet sizing (chapters 10, 14, 15)

Own wording. Formulas that lost square roots in extraction were rebuilt and checked
against numbers the book prints. The square roots were restored from the EPUB formula markup on 2026-11-15. Chapter 15 was revised on 2026-11-14 from
its full-read digest (c15). Chapters 10 and 14 were outside that batch and are unchanged.

## Sharpe, PSR, DSR (chapter 14.7)
- Sharpe = mean excess return over its standard deviation, assuming IID Gaussian
  returns. Both inputs are estimated, so the observed Sharpe is noisy. Annualizing by
  the square root of the average number of returns per year (printed as sqrt(a), EPUB formula markup, checked 2026-11-15) assumes IID.
- PSR: probability the true Sharpe exceeds a benchmark. Use the non-annualized Sharpe
  at the original frequency, sample skew g3, raw kurtosis g4 (3 for Gaussian), T observed
  returns: z = (SR - SR*) * sqrt(T - 1) / sqrt(1 - g3 SR + (g4 - 1)/4 SR^2), PSR = normal
  CDF of z (checked against the printed formula (EPUB formula markup, checked 2026-11-15); directions match the book: PSR rises with
  SR, T and skew, falls with fat tails). Significant if above 0.95. Convert any
  annualized Sharpe back first.
- DSR: PSR with SR* replaced by the expected maximum Sharpe over N trials: sqrt(Var of
  trial Sharpes) * ((1 - g) z(1 - 1/N) + g z(1 - 1/(N e))). The printed expression has this form (EPUB formula markup, checked 2026-11-15). Need an honest N (effectively independent) and the
  trial Sharpe variance; the book defers their estimation to another paper. Above 0.95.
  Units of the trial variance must match the SR units.
- Third law: report a result with all trials that produced it.
- Estimating N and the trial Sharpe variance: a second book, Lopez de Prado's Machine Learning
  for Asset Managers, gives a concrete way to estimate both inputs this section otherwise
  leaves to the analyst, by clustering the trials with ONC and aggregating within clusters;
  see backtesting-and-overfitting.md for the full procedure, Sidak's correction for the
  familywise significance level, and a worked numerical check.

```python
import numpy as np
from scipy.stats import norm, skew, kurtosis
G = 0.5772156649015329
def psr(sr, sr0, T, g3, g4):
    return norm.cdf((sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr * sr))
def exp_max_sr(var_sr, N):
    return np.sqrt(var_sr) * ((1 - G) * norm.ppf(1 - 1 / N) + G * norm.ppf(1 - 1 / (N * np.e)))
def dsr(r, var_trial_sr, N):
    r = np.asarray(r, float); sr = r.mean() / r.std(ddof=1)
    return psr(sr, exp_max_sr(var_trial_sr, N), len(r), skew(r), kurtosis(r, fisher=False))
```

## Report statistics (chapter 14)
- Bets, not trades: a bet runs until the position goes flat or flips sign. Count bets
  per year and average holding period.
- General: time range covering many regimes; average AUM; capacity; leverage (average
  dollar position over AUM); maximum dollar position near average; ratio of longs (near
  0.5 if neutral); annualized turnover; correlation to the universe.
- Return concentration: normalized Herfindahl on positive returns and negative returns
  separately, and on bets per month. 0 equal, 1 one return carries all. Wanted: high
  Sharpe, many bets, high hit ratio, low concentration both tails and in time.
- Drawdown and time under water between consecutive high-water marks, report the 95th
  percentile of each. Runs of same-sign returns make non-IID downside.
- Implementation shortfall: fees and slippage per turnover, dollar performance per
  turnover, return on execution costs (net performance over costs; want a large
  multiple).
- Efficiency: annualized Sharpe, information ratio, PSR and DSR above 0.95.
- Meta-label overlay: accuracy, precision, recall, F1, negative log loss. Accuracy is
  useless with a dominant class; F1 is undefined when no positives are predicted
  (library returns 0). Swap labels so negatives dominate before using F1.
- Attribution by risk class: disjoint categories at each date, one index per category
  from portfolio weights rescaled within category, same for the benchmark universe,
  then metrics on each and on the excess.
- Time-weighted return: profit over capital employed per sub-period, linked
  geometrically; flows at day start in, day end out. The exact formulas were garbled;
  consult the book.

## Strategy risk (chapter 15)
- Strategy risk is the chance the strategy misses its target, not portfolio volatility.
  The book frames it as a question for the chief investment officer, not the chief risk
  officer. [c15 D15.4]
- Symmetric payouts (win +pi, loss -pi, n IID bets a year): per-bet mean pi(2p - 1), so
  Sharpe = (2p - 1) / (2 sqrt(p(1-p))) * sqrt(n). The size pi cancels. p = 0.55 gives
  0.1005 per bet, so Sharpe 2 needs about 396 bets a year (checked). Precision (hit rate
  of taken bets) drives it; passed bets are neither rewarded nor penalised. [c15 D15.1, R15.2, R15.3]
- Precision needed for a target, symmetric case: p = (1/2)(1 + sqrt(1 - n/(theta^2 + n))).
  Weekly bets (n = 52) with a Sharpe target of 2 need p about 0.6336 (checked). [c15 R15.1]
- Asymmetric: win pi_plus, loss pi_minus (negative), d = pi_plus - pi_minus:
  Sharpe = (d p + pi_minus) / (d sqrt(p(1-p))) * sqrt(n). Check: n = 260, -0.01, 0.005,
  p = 0.7 gives 1.173 (checked). [c15 D15.2, R15.4]
- Implied precision for target theta solves a quadratic in p: a = (n + theta^2) d^2,
  b = d (2 n pi_minus - theta^2 d), c = n pi_minus^2. Take the root where the per-bet mean
  d p + pi_minus is positive; for a > 0 that is the larger root. The book's Snippet 15.3 simply returns the plus root, with no sign check and no guard for a negative discriminant, and needs the loss payoff passed as a negative number. Book example, theta 2:
  exact root 0.7222. The book prints 0.72; at 0.72 the Sharpe is 1.915, so the rounding
  overstates what a small move in p buys. The other root, 0.6061, has Sharpe -2 (a sign
  flip, spurious). [c15 R15.5, claims 2 and 3; own sketch below]
- Implied bet frequency: n = theta^2 d^2 p (1-p) / (d p + pi_minus)^2. The book's Snippet 15.4 prints the same closed form, then recomputes the Sharpe and returns nothing if it misses the target (an extraneous-root check); with zero expected payoff it would divide by zero. Symmetric check: p = 0.6 gives
  96 bets a year for Sharpe 2 (checked). [c15 R15.6]
- Zero-expectation precision p0 = -pi_minus / d (2/3 in the example): expected payoff and
  Sharpe are zero, and the bet count needed is unbounded. 2/3 is not the break-even for a
  target; break-even for theta 2 is 0.7222. At p = 0.67 the Sharpe falls to about 0.11, which
  is the sense in which a drop from 0.70 to 0.67 nearly erases the edge. [c15 D15.3, claim 5]
- Monotone directions (book figures 15.2 and 15.3 are absent; the formulas agree): required
  precision rises as the loss grows more negative and as the bet count falls; required bet
  count rises as precision falls. [c15 R15.7]
- Scope: the claim that Sharpe depends on precision rather than accuracy holds for symmetric payoffs. With
  asymmetric payoffs the payoff sizes also enter. [c15 claim 6]
- Probability of failure (book Algorithm 15.4.1, as laid out in its text; the book's Snippet 15.5 listing does not follow steps 3 and 4: it uses a closed-form normal approximation at the observed precision, with scale p(1-p) and no square root or sample-size term, so the sketch below is a correction, not the book's code):
  1. pi_plus = mean of positive outcomes; pi_minus = mean of non-positive outcomes (the
     book's alternative fits a two-Gaussian mixture by the EF3M method).
  2. n = T / y bets a year, with T outcomes spanning y years.
  3. Bootstrap: draw floor(n k) outcomes with replacement, k = years the investor judges
     over. Each draw gives a precision, the share of positive outcomes.
  4. Density of the precisions (book: kernel density; for large k a normal approximation).
     The book prints the normal variance as p(1-p) with no sample-size term. For a
     proportion from m draws the variance is p(1-p)/m. Without the 1/m factor our test
     gave a spread of 0.45 instead of about 0.02, which is not credible. [c15 claim 1]
  5. p_theta* from the asymmetric formula at the target theta.
  6. Strategy risk = share of precision draws below p_theta*. The book says a strategy above
     5 percent would typically be set aside, even with low-volatility instruments. That
     threshold is a rule of thumb, not derived. The developer can lower p_theta* by changing
     pi_minus, pi_plus or n. [c15 R15.8, claim 7]
- Assumes IID bets. Strategy risk versus PSR: both are failure probabilities. PSR does not
  separate the parameters the manager controls (pi, n) from those outside that control (p, theta*);
  strategy risk does, which the book presents as its advantage for design and review.
  The PSR comparison relies on chapter 14, which is outside this batch. [c15 R15.9, claim 8]

```python
import numpy as np
def implied_p(n, pm, pp, theta):
    d = pp - pm; a = (n + theta**2) * d**2; b = (2*n*pm - theta**2*d) * d; c = n * pm**2
    return (-b + np.sqrt(b*b - 4*a*c)) / (2*a)
def strategy_risk(outcomes, years_span, years_judged, theta, n_boot=10000, seed=0):
    x = np.asarray(outcomes, float)
    pos = x > 0
    pp, pm = x[pos].mean(), x[~pos].mean()
    n = len(x) / years_span                      # bets per year
    m = int(np.floor(n * years_judged))          # draws per bootstrap sample
    p_star = implied_p(n, pm, pp, theta)
    idx = np.random.default_rng(seed).integers(0, len(x), size=(n_boot, m))
    p_hat = pos[idx].mean(axis=1)
    return float((p_hat < p_star).mean()), p_star
```

Exercises worth doing (book 15.1 to 15.6):
- 15.1 Weekly-bet viability under a Sharpe target, with symmetric profit-taking and stop-loss
  levels: needed precision, bet frequency, profit-taking level, and an alternative stop.
- 15.2 Sensitivity of the Sharpe to each parameter; which lever is cheapest.
- 15.3 Two years of monthly bets drawn from a two-Gaussian mixture: first four moments,
  annualized Sharpe, PSR, decision at 95 percent.
- 15.4 Strategy risk for the 15.3 mixture at the 5 percent level, and consistency with PSR.
- 15.5 Which of PSR and strategy risk is more accurate, and how they complement each other.
- 15.6 Revisit the chapter 13 trading rules: is the asymmetry sensible, and which precision
  ranges do the figures imply at daily and weekly frequency.

## Bet sizing (chapter 10)
- A good classifier still loses with wrong sizes.
- From probabilities: binary z = (p - 1/2) / sqrt(p(1-p)), size = 2 Phi(z) - 1. Multi
  class: take the top probability p~, z = (p~ - 1/|X|) / sqrt(p~(1-p~)), size = side *
  (2 Phi(z) - 1). Same probability means a different size when there are more classes.
  Meta-labeling probabilities map directly. Calibration errors pass through.
- From concurrency: net open longs minus shorts, fit a two-Gaussian mixture, size from
  the mixture CDF rescaled so zero concurrency means zero size; or budget variant, open
  longs over historical max minus open shorts over historical max (one extreme period
  sets the scale).
- Average active bets: position at each time is the mean size of bets started and not
  yet ended, which cuts turnover versus overwriting.
- Discretize to a step d in (0, 1] (figure uses 0.2, exercise tests 0.01, 0.05, 0.1). The book's listing then caps the result at 1 and floors it at -1, and does not validate the step size range.
- Dynamic size and limit price: with forecast f, price p, x = f - p, width omega, size
  m = x / sqrt(omega + x^2), target = integer part of m times max position Q,
  calibrate omega = x^2 (m*^-2 - 1). Limit price is the average of f - m sqrt(omega /
  (1 - m^2)) over the unit steps between current and target (roots restored and checked
  against the book's 97, 95 and 112.3657 example).

### Ensemble bet sizing (a second book's method)

A second book, Lopez de Prado's Machine Learning for Asset Managers (MLAM), gives a bet-sizing
rule for an ensemble of n independent binary classifiers voting on the same bet, building on
the same expected-Sharpe-ratio sizing idea as the single-classifier z formula above [MLAM
c5]: if each vote is correct with probability p, the fraction of votes in favor follows a
Binomial(n, p) distribution, which the central limit theorem approximates as Gaussian for
large n, or more precisely as a rescaled Student-t with n - 1 degrees of freedom for finite n
via the de Moivre-Laplace relationship between the two [MLAM c5]:

```
formula_notation:
p_hat = (1/n) * sum_{i=1}^{n} y_i
t = (p_hat - 1/2) / sqrt(p_hat*(1-p_hat)/n)
m = 2 * t_{n-1}(t) - 1
```

where y_i in {0, 1} is the i-th classifier's vote, p_hat is the fraction of the n votes in
favor, t_{n-1} is the Student-t CDF with n - 1 degrees of freedom, t is that standardized
vote-margin statistic, and m plays the same role
the single-classifier size 2*Phi(z) - 1 plays above: a signed size in [-1, 1]. This is a peer
method to the single-classifier binary z-formula, for the specific case where the size should
reflect agreement across several independent votes rather than one classifier's own predicted
probability. `[book-only]` -- the Binomial/Student-t ensemble sizing rule above is read from
the text and not independently re-derived or re-run by a script in this skill.

## Per-claim rule
Pair every Sharpe with T, skew, kurtosis, trial count N and the family-wise adjusted
number. With monthly data T is small; say so.

## Revision 2026-11-14
Source: full-read digest c15 (chapter 15), checked against the book text and own sketches.
- Added (c15, R15.1): closed form for the symmetric precision needed, p = (1/2)(1 + sqrt(1 - n/(theta^2 + n))).
- Corrected (c15, claims 2 and 3): the implied precision for Sharpe 2 is 0.7222, not 0.72; the
  minus root is spurious (Sharpe -2 at 0.6061), and the root choice is now stated.
- Corrected (c15, D15.3): 2/3 is the zero-expectation precision p0, not the break-even for a
  target. The remark about erasing the profit now gives the Sharpe values (1.17 at 0.70, about 0.11 at 0.67).
- Added (c15, R15.6): implied bet frequency formula, checked (96 bets at p = 0.6, Sharpe 2).
- Added (c15, Algorithm 15.4.1): estimation of the two payoffs, bets per year, bootstrap draws,
  strategy-risk test and the 5 percent rule as a rule of thumb.
- Corrected (c15, claim 1): the printed normal approximation variance p(1-p) lacks the 1/m term;
  with 1/m the bootstrap and the normal approximation agree in our test.
- Added (c15, R15.7, claim 6): monotone directions (figures absent) and the scope of the
  precision-versus-accuracy claim.
- Added (c15, R15.8, R15.9): threshold status and the PSR comparison (chapter 14 not in batch).
- Added: strategy_risk sketch and exercises 15.1 to 15.6. Sketches were run with
  python -I -X utf8 (implied_p, strategy_risk, the existing PSR and DSR block) and all checks pass.
- Unchanged: chapters 10 and 14 (outside the c15 batch).

## Revision 2027-01-01

Source: Machine Learning for Asset Managers (MLAM), chapter 5, folded in alongside this
file's existing AFML (chapters 10, 14, 15) material.
- Added: ensemble bet sizing for n independent classifier votes (the Student-t/de
  Moivre-Laplace size m), as a peer method to the existing single-classifier binary z-formula.
- Added: a pointer from the DSR section to backtesting-and-overfitting.md's new
  ONC-based effective-number-of-trials and Sidak's-correction material, which gives a concrete
  estimation procedure for N and the trial Sharpe variance that this section's own DSR formula
  otherwise leaves to the analyst.
