# Data structures and labels (book chapters 1 to 3)

All wording is my own. Facts come from the full-read digests of the front matter and chapters 1 to 3, checked against the book text where a digest was unclear. Bracketed keys such as [c02] name the book file. The book's code listings are not in the extracted text, so the methods are described here and the checks live in `scripts/labels_weights_sketches.py` (own code, numpy, pandas and scipy only; run with `python -I -X utf8`).

## Map of the book

- Part 1 Data Analysis: chapters 2 to 5. Part 2 Modelling: chapters 6 to 9. Part 3 Backtesting: chapters 10 to 16. Part 4 Useful Financial Features: chapters 17 to 19. Part 5 High-Performance Computing Recipes: chapters 20 to 22 [ftoc, p01 to p05]. The part pages settle the chapter 1 digest's conflict: the grouping in its Table 1.1 is not the part structure.
- Chapter 22 has no exercises. Each chapter defines its own notation, and the code is the reference when in doubt [c01 Q9].

## Research process (chapter 1)

- Sisyphus paradigm [c01 1.2.1]: asking each researcher for a full strategy within months yields either an overfit backtest that looks good by chance or a crowded factor with a low Sharpe ratio. Even a real edge cannot pay for the whole group, so the strongest people leave. This is the book's main reason projects fail.
- Meta-strategy paradigm [c01 1.2.2]: run research as a factory with specialist stations and a shared process, as national laboratories run science. One credible strategy takes nearly the effort of a hundred, because curation, HPC, software, features, execution simulation and backtesting must all exist first.
- Production chain, in order [c01 1.3.1]:
  1. Data curators collect, clean, adjust and deliver data, including corporate events (splits, rolls, voting rights, bond recalls) and currency trading without a central order book.
  2. Feature analysts turn data into predictive signals and catalogue them. A finding is not a strategy by itself.
  3. Strategists name the economic mechanism by which the strategy takes money from other participants. The strategy is a white-box experiment that tests that theory, even when features come from a black box.
  4. Backtesters test many scenarios, count the trials used to find the strategy, and estimate the probability of backtest overfitting. Results go to management.
  5. The deployment team checks that production code is logically identical to the prototype and cuts latency (scheduling, vectorisation, multiprocessing, GPUs, distributed computing).
  6. Portfolio oversight runs five stages: embargo (run on data after the backtest end date), paper trading on a live feed, graduation to a real position, re-allocation (start small, grow while performance holds, shrink with decay), and decommissioning after long underperformance that undermines the theory. New versions run beside old ones through the same lifecycle.
- Feedback rule: the chapter 1 digest says backtest results go to management only. It does not state a rule against feeding them back into feature research. Treat that rule as my inference.
- Overfitting habit [c01 1.3.2]: ask in what way each result may be overfit; be sceptical of your own work and test whether it adds value; quantify each backtest's overfitting (chapters 11 to 15); prefer allocation methods that do not chase in-sample signals (chapter 16).
- Ten pitfalls and remedies [c01 Table 1.2]:

| Pitfall | Remedy | Chapter |
|---|---|---|
| Sisyphus paradigm | meta-strategy paradigm | 1 |
| research by backtesting | feature importance analysis | 8 |
| chronological sampling | volume clock (information-driven bars) | 2 |
| integer differentiation | fractional differentiation | 5 |
| fixed-horizon labeling | triple-barrier labeling | 3 |
| learning side and size together | meta-labeling | 3 |
| weighting non-IID samples | uniqueness weights, sequential bootstrap | 4 |
| cross-validation leakage | purging and embargo | 7, 9 |
| walk-forward (historical) backtesting | combinatorial purged cross-validation | 11, 12 |
| backtest overfitting | synthetic-data backtests, deflated Sharpe ratio | 10 to 16 |

- Challenge map [c01 1.3.2]: data (chapters 2 to 5, 17 to 19); software (write your own classes); hardware (20 and 22; quantum methods in 21); math (experimental work before proof; 5, 11 to 18, 20, 21); meta-strategy (7 to 10, 16); overfitting (11 to 16). The flat text loses the table's column positions, so use these prose pointers.
- Reader and prerequisites [c01 1.4, 1.5]: the book is advanced, not for newcomers, and does not cover the newest deep architectures. Some structures (meta-labeling, the triple barrier, fractional differentiation) may only make sense after running a portfolio. Prerequisites span practical ML, microstructure, portfolio management, statistics, econometrics, linear algebra, optimisation, information theory and parallel computing. Python with numpy, pandas, scipy, scikit-learn, multiprocessing and matplotlib is assumed.
- The author's view that backtest overfitting is the most important open problem in mathematical finance is an opinion [c01 Q8]. Treat it as motivation, not evidence.
- Sharpe caution [c01 Ex 1.7]: a Sharpe above 2 that is reproduced in an independent backtest can still be a false discovery. The exercise cites 95 percent confidence without saying what the confidence refers to.

## Data types and timing (chapter 2.1 to 2.2)

- Start from raw data. A processed dataset from someone else tends to rediscover what others already know [c02 2.1].
- Four types [c02 2.2, Table 2.1]: fundamental (assets, liabilities, sales, costs, earnings, macro variables; reported quarterly, with a lag); market (prices, yields, implied volatility, volume, dividends and coupons, open interest, quotes and cancellations, aggressor side); analytics (analyst recommendations, credit ratings, earnings expectations, news sentiment, already processed by someone else at a price, often with an opaque method and many buyers); alternative (satellite and CCTV imagery, search volumes, social media and chat, metadata). Alternative sources are grouped as produced by individuals, by business processes, or by sensors [c02 2.2.4].
- Fundamental timing [c02 2.2.1]: date a value by when it became public, not by the period it describes. The book's example is a vendor that indexes values by the last covered date, which often precedes release by about 1.5 months. Backfilled and reinstated values create look-ahead. Some vendors store each release and revision with its own date; assigning the final revised value to the first release date is a common error. The book says many factor papers use misaligned data and many findings fail once aligned (no count is given). Fundamental data is low frequency and heavily regularised, so it rarely carries much edge alone, though it can add value combined with other types [c02 2.2.1].
- As-of join: for each timestamp take the latest release public at or before it. `as_of_join` returns NaN before the first release and uses a release on the same timestamp (checked).
- Market data [c02 2.2.2]: raw feeds (FIX messages, responses to bid-wanted-in-competition requests) let you rebuild the trading book, and each participant leaves a footprint. The book cites time-weighted execution footprints that predatory algorithms exploit, and round-lot patterns that reveal the share of manual volume. It says FIX data exceeds 10 TB a day, which makes it hard to process.
- Alternative data [c02 2.2.4]: primary information that reaches the market before conventional sources. The book's example is tanker, drilling and pipeline activity appearing months before the related earnings and price moves. Costs and privacy are drawbacks. The author's heuristic: data that is hard to store, clean and run may be more valuable, because rivals may have given up on it.

## Bars (chapter 2.3)

- Most ML methods need a table with one row per bar. Standard bars keep timestamp, open, high, low, close, VWAP and volume [c02 2.3].
- Time bars: avoid for modelling. Markets do not process information at a fixed clock rate, so quiet periods are oversampled, and time-sampled returns show serial correlation, heteroscedasticity and non-normality [c02 2.3.1.1].
- Tick bars close after a fixed number of trades (the book's example is 1,000). The book reports tick-sampled returns closer to IID Gaussian than time-sampled ones, citing older work. Pitfall: an auction can print one trade equal to thousands of ticks, so outliers need handling [c02 2.3.1.2].
- Volume bars close after a fixed number of units traded. Tick counts depend on order fragmentation: one order of 10 and ten orders of 1 give different tick counts for the same volume. The book reports volume sampling closer still to IID, and microstructure work (chapter 19) uses a volume clock [c02 2.3.1.3].
- Dollar bars close after a fixed traded value. Argument: the shares a dollar amount buys depend on price level, so after a stock doubles the same dollar sale needs half the shares. Empirical claim: on E-mini S&P 500 futures, bars per day vary much less over time with dollar bars than with tick or volume bars (the figure is not in the extraction). Dollar bars also cope better with splits, issuance and buybacks. A variant ties the threshold to free-float market capitalisation or to debt outstanding [c02 2.3.1.4].
- Checks the exercises ask for [c02 Ex 2.1, 2.2]: weekly bar counts and their stability, serial correlation of returns, dispersion of monthly return variances, and a normality test (Jarque-Bera is one choice).

## Information-driven bars (chapter 2.3.2)

- Tick rule [c02 2.3.2]: each tick gets a sign b_t in {-1, +1}. An unchanged price repeats the previous sign; otherwise the sign is the direction of the change. The starting value is the final sign of the previous bar. `tick_rule` implements it (checked).
- Tick imbalance bars: theta_T is the sum of signs over the bar. Its expected value at bar start is E0[T] times (2P[b=1] - 1), where E0[T] is the expected bar length and P the buy-tick probability, both exponentially weighted over past bars. Close at the first T where |theta_T| reaches that expectation in absolute value. Persistent one-sided flow closes bars sooner [c02 2.3.2.1].
- Volume and dollar imbalance bars: weight each tick by its size v_t (units or dollars). With v+ = P(b=1) E0[v|b=1] and v- = P(b=-1) E0[v|b=-1], E0[theta_T] = E0[T](v+ - v-). Close when |theta_T| reaches E0[T] times |2 v+ - E0[v_t]|. The bar size adapts to corporate actions [c02 2.3.2.2].
- Runs bars use one-sided counts, not the net sum: theta_T is the larger of the buy and sell counts, with expected value E0[T] times max(P, 1 - P). Sequence breaks do not offset counts. Volume and dollar runs bars replace counts with sizes, with expected value E0[T] times max(P E0[v|b=1], (1 - P) E0[v|b=-1]) [c02 2.3.2.3, 2.3.2.4]. The extracted formulas are partly garbled, so absolute-value bars are read as intended.
- The book says practitioners use information-driven bars but they are not yet in the journal literature. That is the author's statement [c02 2.3].
- Practical notes (mine, not from the book): seed the first expectations with a rough guess and check that the threshold never collapses to zero. Test a bar generator on synthetic one-sided flow before real data.

## Multi-product series (chapter 2.4)

- Problems: irregular coupons and dividends, corporate actions, spreads with changing weights, baskets needing rebalancing or reinvestment, index changes and expiring contracts. Mishandling creates a structural break that misleads research (chapter 17) [c02 2.4].
- ETF trick [c02 2.4.1]: convert a basket, spread or rolling futures position into a series that tracks $1 invested in it, so later code can assume a non-expiring cash product. Reasons: changing weights can make a spread converge with no price move; spreads can go negative; constituents trade at different times, so crossing the bid-ask spread is a real cost.
  - Inputs per bar and instrument: raw open and close, USD value of a price point (with FX), volume, and carry, dividend or coupon (which can also carry margin or funding cost). Each instrument must be tradeable at both t-1 and t.
  - Steps: mark rebalance and roll bars. At each one set holdings from the target weights, normalised by the sum of absolute weights and sized to current value at the next open and point value; holdings stay fixed in between. The price change on the first bar after a rebalance is close minus open; otherwise it is close minus previous close. Update K_t from K_0 = 1. Treat rebalance cost as a negative dividend and keep it out of K_t, because the book says embedding it would make shorting the spread show fictitious profits at rebalances [c02 2.4.1 text]. Tradeable volume is the minimum over instruments of volume divided by absolute holdings (read from a garbled expression). Pass K_t to modelling code as one series. The book's rebalance cost and per-unit bid-ask cost depend on the owner's cost inputs; verify them before reuse [c02 2.4.1].
  - Unclear: whether carry sits inside the holdings sum, and the exact normalisation. Both are read from the prose.
  - Suggested check (mine, not in the book, not run): with one instrument and weight 1, K_t should track compounded price returns, apart from the first open-to-close bar.
- PCA weights [c02 2.4.2]: eigen-decompose the covariance matrix. For a target risk share R_n on each component, the component weight is sigma times the square root of R_n over the eigenvalue. The radical is missing from the extraction, so the square-root form is inferred from the risk-share identity. Map back with the eigenvectors. In the printed code the risk target multiplies the loadings before the mapping, with no separate rescaling pass; the target changes total risk, not the split. With no split given, the book puts all risk on the smallest-eigenvalue component. Inverse-variance weights still load the high-variance components.
- Single futures roll [c02 2.4.3]: the gap at each roll is the new contract's open minus the close of the bar just before the roll (a cross-bar gap). Cumulate the gaps and subtract them from raw prices. A forward roll aligns the start of the rolled series with the raw start; a backward roll aligns the end. The text names Bloomberg fields (generic ticker, open, last, VWAP). The book calls roll adjustment practitioner knowledge that textbooks often omit [c01 Q7]. Use rolled prices for P&L and raw prices for sizing. Rolled prices can go negative in contango (the book's examples are cotton and natural gas), so compute returns as rolled change over the previous raw price and build the index as the cumulative product of (1 + return).

## Event sampling (chapter 2.5)

- Reason: some learners (SVMs, for instance) scale poorly with sample size, and informative rows improve accuracy. Example: predicting the sign of the next 5 percent move at random times is hard, but conditioning on events gives more informative examples [c02 2.5].
- Constant-step (linspace) and uniform downsampling ignore relevance. Linspace depends on an arbitrary step and the seed bar; uniform sampling removes the seed dependence. Neither guarantees the most informative rows [c02 2.5.1].
- Event-based sampling takes rows only after something happens: a structural break, an extracted signal, a microstructure event, a macro release, a volatility spike or a spread far from equilibrium. If the events are not predictive, redefine the events or the features [c02 2.5.2].
- Symmetric CUSUM [c02 2.5.2.1]: S+ is floored at zero and S- capped at zero, both driven by one-step surprises. S_t = max(S+, -S-), and a sample is taken when S_t reaches h (the printed code uses strict comparisons, tests the negative side first, and skips the first observation). Only run-ups or run-downs since the last reset count, and a series that hovers near the threshold does not fire repeatedly, unlike band signals. The book's expectation is the previous observation, so the filter works on changes. `cusum_events` fires when S_t reaches h and resets the accumulator that fired. Checks: steps of 0.02 with h = 0.05 fire at positions 2, 5 and 8; alternating +0.03 and -0.03 never fire; a single -0.06 step fires at once, provided it is not the first observation, which the printed loop skips.
- Settled by the listing of Snippet 2.4: only the accumulator that fired is reset. The script does the same.
- Threshold h: the book gives no default. Its examples use 0.05 on returns [c02 Ex 2.4, 2.5], the standard deviation of daily returns [c03 Ex 3.1], or twice the standard deviation of the series [c05 Ex 5.6]. Choosing h by performance is a trial and must be counted (chapter 11).

## Labels (chapter 3)

- Every feature row needs a label; this chapter produces them [c03 3.1].
- Fixed-horizon labels [c03 3.2]: compare the return over the next h bars with a threshold tau and label -1, 0 or +1. The book says this is the common approach in finance ML papers, a survey claim that needs a literature count. Objections: (a) time bars have poor statistics; (b) a constant tau ignores volatility. With tau = 0.01, Gaussian bars of volatility 1e-4 are all labeled 0, and bars of volatility 1e-2 are 68 percent labeled 0 (`zero_share_fixed_tau`, my check); (c) the path is ignored, so stop-outs are not modelled. Dynamic thresholds and volume or dollar bars help with (b); nothing in the book fixes (c).
- Dynamic thresholds [c03 3.3]: scale profit-take and stop-loss with the bet's risk, using an exponentially weighted standard deviation of returns with span span0 days (the book's Snippet 3.1 role, applied at intraday estimation points). Check the estimator for look-ahead.
- Triple barrier [c03 3.4]: an upper and a lower horizontal barrier at multiples of a width trgt, and a vertical barrier h bars after the event. The first touch decides: upper gives +1, lower gives -1, and the vertical barrier gives the sign of the return (the book's preference) or 0. The path matters, and the barriers need not be symmetric. Store t1, the first-touch time, for every row.
- Configurations [c03 3.4], written [upper, lower, vertical]: [1,1,1] standard set-up; [0,1,1] exit after h bars unless stopped out; [1,1,0] profit or stop with no expiry; [0,0,1] fixed horizon, still useful with information-driven bars; [1,0,1] ignores interim losses; [1,0,0] can hold a loser for years; [0,1,0] and [0,0,0] are illogical.
- Learning side and size [c03 3.5]: when no model supplies the side, use symmetric horizontal barriers (or none) so the side does not change timing. The first touch is found per event with the parallel engine of chapter 20 (mpPandasObj), and the earliest of the three touch times is kept. The side defaults to long. In the printed no-side getEvents (Snippet 3.3), ptSl is a single number used for both barriers, and minRet drops events whose target does not exceed it. The vertical barrier is the first bar at or after numDays days; the offset is in calendar days and only the snap to a bar uses the bar calendar (checked against the printed snippet). Output: ret and a bin in {-1, 0, 1}. Labeling vertical touches as 0 is left to exercise 3.3. Cost: 1e6 events against 1e3 bars means up to 1e9 checks on one instrument, so parallel execution is needed.
- Meta-labeling [c03 3.6, 3.7]: the primary model supplies the side. A secondary binary model learns whether the primary's bet makes money at the first touch (1) or not (0), and its predicted probability sizes the bet. Barriers may be asymmetric here: the first ptSl factor scales the upper width, the second scales the lower width, and zero disables a barrier. A lower-barrier touch is 0 by implication. The printed code gives a meta label of 1 only when the side-adjusted return at the first touch is positive, and 0 otherwise, so a vertical touch with a non-positive return is 0; `first_touch` follows this.
- Why meta-labeling [c03 3.7]: start from a primary model with high recall, then let the secondary model filter false positives, which raises precision and F1. ML sits on a white-box base and decides size rather than side, so it overfits less. Long and short books can use different primaries. Accuracy on small bets and inaccuracy on large bets are costly, so sizing gets its own model (chapter 10). The F1 gain depends on high recall in the primary; the book does not test that here.
- Evaluation [c03 3.7, Ex 3.5]: the ROC curve shows the false-positive trade-off, and the confusion matrix gives the counts (true and false positives and negatives). Precision = TP / (TP + FP), recall = TP / (TP + FN), accuracy, and F1 as their harmonic mean (chapter 14). Compare the primary alone with primary plus filter on the same test set, not against nothing.
- Limits (my reading): the meta-model cannot create trades the primary does not propose; keep barrier definitions identical between labeling and live use; every feature must be known at event time.
- Quantamental use [c03 3.8]: meta-labeling can sit on any primary forecast, whether ML, econometric, technical, fundamental or a human call. Secondary features can include market, biometric and psychological data. The book's examples (a discretionary manager who is more accurate near structural breaks and less accurate when fatigued) are hypothetical, and its forecast that discretionary funds will all become quantamental is an opinion.
- Dropping rare labels [c03 3.9]: some classifiers fail on very imbalanced classes, so the book removes labels whose share falls below a minimum (minPct), repeating until two classes remain. The printed code drops only the rarest class on each pass and stops when fewer than three classes remain; `drop_rare` does the same. Record what was removed. The book attributes one scikit-learn failure to plain numpy arrays being used instead of pandas objects, and says it is unlikely to be fixed (issue 8566).
- Pipeline order from the exercises [c03 Ex 3.1, 3.2]: dollar bars, CUSUM event sampling, a one-day vertical barrier, the triple barrier with equal factors, labels, then removal of rare labels.

### Trend-scanning labels (a second book's method)

A second book, Lopez de Prado's Machine Learning for Asset Managers (MLAM), gives a labeling
method aimed at regression and trend-following settings, as an alternative to the
fixed-horizon and triple-barrier methods above [MLAM c5]: for each event start, fit an
ordinary-least-squares trend (price or log-price against bar index) over several candidate
look-forward horizons, and pick the horizon whose fitted slope has the largest absolute
t-value, not the largest slope itself. The label's sign is the sign of that slope, and the
t-value itself is usable downstream as a sample weight or as a regression target, since it
reflects how confidently trending (not just how steep) that window was [MLAM c5].

```
formula_notation:
t_hat = beta_hat_1 / se(beta_hat_1)      # from the per-horizon OLS fit, maximized over horizons
```

`[book-only]` -- the horizon-selection-by-largest-t-value rule and the OLS t-statistic formula
above are read from the text and not independently re-derived or re-run by a script in this
skill.

The event's end time for purging purposes is the end of the longest scanned window, not the
end of the winning horizon: a model trained at event-start time could not have known in
advance which horizon would win, so every bar inside the longest candidate window was used in
forming that label and must be treated as within the label's span for purged cross-validation
(gate 3 in SKILL.md), even though the realized label looks forward only as far as the winning
horizon [MLAM c5].

Caveats carried over from the source material, not re-derived as open questions: the worked
illustration in the source material had an undefined plotting variable in a diagnostic scatter
plot, fixed by reading the intended color argument as the t-value series itself; and a
noiseless, perfectly linear trend produces an infinite t-value (zero standard error), which a
naive implementation that replaces non-finite t-values with zero would then treat as the
weakest possible trend rather than the strongest, the opposite of the intended ranking. An
implementation should guard against this (for instance by treating a non-finite t-value as the
largest possible magnitude, not as zero) before relying on the ranking.

## Exercises (subjects only)

- Chapter 1: move from discretionary to quantamental work (1.1); the most important open problem in mathematical finance (1.2); the quant share of hedge fund assets and a top-ten profitability ranking, both external (1.3, 1.4); econometrics against ML (1.5); black-box objections against human judgment (1.6); a Sharpe above 2 in an independent backtest (1.7); conflicts of interest for advisers against algorithms (1.8).
- Chapter 2: tick, volume and dollar bars compared on E-mini data (2.1); dollar against dollar imbalance bars (2.2); PCA weights for an E-mini and Euro Stoxx spread, using exchange rates at roll dates (2.3); 5 percent bands against a symmetric CUSUM (2.4); CUSUM on absolute returns (2.5).
- Chapter 3: dollar bars, CUSUM, a one-day vertical barrier, the triple barrier and labels (3.1); remove rare labels (3.2); label vertical touches as 0 (3.3); trend-following with asymmetric meta-labels and a random forest (3.4); mean reversion on Bollinger bands with meta-labels, comparing primary accuracy with secondary precision, recall, F1 and accuracy (3.5).

## Known gaps

- Figures and the column alignment of Table 2.1 are absent. Snippets 2.1 to 2.4 and 3.1 to 3.8 are legible in the listing images, and the lines above describe them.
- Chapter 3 formulas carry stray symbols, and exponents such as 1E-2 are read from the text. Snippet 3.2 is said to take four arguments but the prose lists five; the printed listing has four, with trgt inside events.
- The book says the symmetric CUSUM matches a Fama-Blume filter rule under a Lam and Yam construction. I did not check that equivalence [c02 2.5.2.1].

## Revision 2026-11-14

Corrected:
- Chapter 1 Sharpe caution [c01 Ex 1.7]: now refers to a result reproduced in an independent backtest, as the exercise does (the old wording said replicated on the same dataset).
- Fundamental release lag [c02 2.2.1]: now often about 1.5 months, as the book text says (the old wording was roughly six weeks). Checked against the text.
- Dollar bars [c02 2.3.1.4]: the claim that they are best when prices move a lot is replaced by the book's price-level argument and its corporate-action point.
- Tick-runs expectation [c02 2.3.2.3]: restated as E0[T] times max(P, 1 - P). The note on a mistyped formula now says the extracted formulas are garbled in places.
- Seeding advice [c02 2.3.2]: moved to a labelled practical note, because the book does not discuss seeding.
- ETF trick [c02 2.4.1]: the one-instrument check is labelled as my suggestion. The shorting-the-spread remark stays, because the book text supports it.
- CUSUM [c02 2.5.2.1]: the old sketch reset only one side and fired on a strict inequality, which is what the printed Snippet 2.4 does; the image settles the reset rule as one-sided. The current sketch fires when the threshold is reached, so it differs from the printed code on exact equality. It uses the verified `cusum_events`.
- Threshold h [c02 Ex 2.4, c03 Ex 3.1, c05 Ex 5.6]: the three example choices are now listed.
- Symmetric barriers [c03 3.5]: the requirement is softened to a recommendation, because the book states the rule for the case with no side model.
- Meta-labeling sizing [c03 3.6]: the statement that the model acts only on a 1 is replaced by the book's sizing rule, in which the predicted probability sizes the bet.
- Rare labels [c03 3.9]: the printed Snippet 3.8 settles it as one rarest class per pass.
- Backtest feedback [c01 1.3.1]: the rule against feeding results back is marked as my inference.

Added:
- Part map from the table of contents and part pages [ftoc, p01 to p05], resolving the chapter 1 conflict in the digest.
- Ten-pitfall table, production-chain detail and oversight stages [c01 Table 1.2, 1.2, 1.3.1].
- Challenge map as prose pointers, reader and prerequisite notes, Sharpe caution [c01 1.3.2, 1.4, 1.5, Ex 1.7].
- Data-type examples, alternative-data taxonomy and the as-of join [c02 2.2, Table 2.1].
- Tick rule and the four information-driven bar families with their expectations [c02 2.3.2].
- ETF trick steps, PCA weight rule and single-roll details [c02 2.4].
- Event sampling reasons and checks for `cusum_events` [c02 2.5].
- Fixed-threshold label check (zero share 1.000 and 0.681) and the three objections [c03 3.2].
- Triple-barrier configurations, the vertical-barrier calendar note and the cost of barrier checks [c03 3.4, 3.5].
- Meta-label evaluation, the quantamental section and drop-rare details [c03 3.7 to 3.9].
- Smaller additions: the low-frequency note on fundamental data [c02 2.2.1], the cost-model caveat for the ETF trick [c02 2.4.1], the roll-knowledge remark [c01 Q7], the ROC mention [c03 3.7], and the Fama-Blume equivalence as an open check [c02 2.5.2.1].
- Exercise subjects for chapters 1 to 3, and the known-gaps list.
- Script `scripts/labels_weights_sketches.py` (as_of_join, tick_rule, cusum_events, first_touch, drop_rare, zero_share_fixed_tau). Its checks pass under `python -I -X utf8`.

## Revision 2027-01-01

Source: Machine Learning for Asset Managers (MLAM), chapter 5, folded in alongside this
file's existing AFML (chapters 1 to 3) material.
- Added: trend-scanning labels as a peer method to fixed-horizon and triple-barrier labeling,
  with the OLS-per-horizon, maximum-absolute-t-value selection rule, the purging note that the
  label's span for gate 3 is the longest scanned window rather than the winning horizon, and
  two caveats carried over from the source material (an undefined plotting variable in the
  source's own diagnostic, and the non-finite-t-value-on-a-noiseless-trend failure mode).
