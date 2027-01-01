# Book coverage map, front matter, appendices and bibliography pointers

Paraphrase only. This file maps *Advances in Financial Machine Learning* (Lopez de Prado)
to the skill: which chapter holds which topic, what the front and back matter contain,
which listings survive in the extraction, and which book numbers need checking before
reuse. It was built on 2026-11-14 from full-read digests of all 22 chapters, the front
matter, the part pages, the index and the bibliography pages (digest keys c01 to c22,
f_01 to f_06, fcover, ftoc, eula, p00 to p05, b_01).

Use it to find where a topic sits, which chapter a number comes from, and what is
absent. Method steps live in SKILL.md and the topic files. Where a figure or listing is
absent from the extraction, this file says so and reconstructs nothing.

## 1. Chapter map

Part assignment follows the part pages (p01 to p05). Table 1.1 in chapter 1 agrees with them, and
groups chapters the same way.

| Ch | Part | Title | Sections and tables | Exercises | Listings in extraction | Topic file |
|---|---|---|---|---|---|---|
| 1 | Preamble | Financial ML as a distinct subject | 1.1 to 1.7; Tables 1.1, 1.2 | 1.1 to 1.8 | none | SKILL.md Steps 0 and 8, section 6 here |
| 2 | 1 Data Analysis | Financial data structures | 2.1 to 2.5; Table 2.1 | 2.1 to 2.5 | 2.1 to 2.4 read from images | data-and-labels.md |
| 3 | 1 | Labeling | 3.1 to 3.9 | 3.1 to 3.5 | 3.1 to 3.8 read from images | data-and-labels.md |
| 4 | 1 | Sample weights | 4.1 to 4.8 | 4.1 to 4.7 | 4.1 to 4.11 read from images | weights-and-bootstrap.md |
| 5 | 1 | Fractionally differentiated features | 5.1 to 5.7; Table 5.1 | 5.1 to 5.6 | 5.3 present; 5.1, 5.2, 5.4 legible in images | weights-and-bootstrap.md |
| 6 | 2 Modelling | Ensemble methods | 6.1 to 6.7 | 6.1 to 6.5 | 6.1 and 6.2 legible in images | weights-and-bootstrap.md |
| 7 | 2 | Cross-validation in finance | 7.1 to 7.5 | 7.1 to 7.5 | 7.1 to 7.4 legible in images | purged-cv-and-importance.md |
| 8 | 2 | Feature importance | 8.1 to 8.6 | 8.1 to 8.5 | 8.2 to 8.10 captions; 8.1 is a box | purged-cv-and-importance.md |
| 9 | 2 | Hyper-parameter tuning with CV | 9.1 to 9.4 | 9.1 to 9.6 | 9.1 to 9.4 read from images | purged-cv-and-importance.md |
| 10 | 3 Backtesting | Bet sizing | 10.1 to 10.6 | 10.1 to 10.7 | 10.1 to 10.4 read from images | statistics-and-sizing.md |
| 11 | 3 | The dangers of backtesting | 11.1 to 11.6 | 11.1 to 11.5 | none; 11.1 is a box | backtesting-and-overfitting.md |
| 12 | 3 | Backtesting through CV | 12.1 to 12.5 | 12.1 to 12.5 | none; purged class from ch7 absent | backtesting-and-overfitting.md |
| 13 | 3 | Backtesting on synthetic data | 13.1 to 13.7; Table 13.1 | 13.1 to 13.6 | 13.1, 13.2 read from images | backtesting-and-overfitting.md |
| 14 | 3 | Backtest statistics | 14.1 to 14.9; Table 14.1 | 14.1 to 14.7 | 14.1 to 14.4 present as images (checked); 14.5 is a box | statistics-and-sizing.md |
| 15 | 3 | Understanding strategy risk | 15.1 to 15.4 | 15.1 to 15.6 | 15.1 to 15.5 present as images (checked; 15.2 shows no output) | statistics-and-sizing.md |
| 16 | 3 | Machine learning asset allocation | 16.1 to 16.8; Appendices 16.A.1 to 16.A.4; Table 16.1 | 16.1 to 16.5 | 16.1 to 16.3 readable in images; 16.4 cropped; 16.5 opening lines only | clustering-and-structure.md |
| 17 | 4 Useful Financial Features | Structural breaks | 17.1 to 17.4; Table 17.1 | 17.1 to 17.5 | 17.1 to 17.4 readable in images | features-and-compute.md |
| 18 | 4 | Entropy features | 18.1 to 18.8 | 18.1 to 18.5 | 18.1 to 18.4 readable in images | features-and-compute.md |
| 19 | 4 | Microstructural features | 19.1 to 19.7 | 19.1 to 19.12 | 19.1, 19.2 readable in images | features-and-compute.md |
| 20 | 5 HPC Recipes | Multiprocessing and vectorization | 20.1 to 20.6 | 20.1 to 20.6 | 20.7 flattened; the rest read from images | features-and-compute.md |
| 21 | 5 | Brute force and quantum computers | 21.1 to 21.6 | 21.1 to 21.5 | 21.1 to 21.7 read from images | none; section 6 |
| 22 | 5 | HPC computational intelligence and forecasting (Wu and Simon) | 22.1 to 22.8 | none | none | none; section 6 |

## 2. Front matter

- Half-title and cover (f_02, fcover): title and author name. The cover image is not in the extraction.
- Copyright (f_03): 2018, John Wiley and Sons. The disclaimer says the strategies may not suit every reader and gives no warranty of accuracy. Views in the book are the author's, not those of his affiliations. The three ISBN lines pass the ISBN-13 check. The media note mentions a companion download, which was not fetched.
- Dedication (f_04): the printed wording calls Professor Jonathan M. Borwein the author's coauthor and friend, and dedicates the book to his memory (1951 to 2016 as printed).
- Epigraph (f_05): from John Arbuthnot's 1692 preface. The paraphrase says that where mathematical reasoning is available, other methods are a mistake. It sets the book's stance and is not a result.
- Endorsements (f_01): sixteen reviewer blurbs. They are promotional and are not evidence. One says the book includes Python code, but no code is in the extraction.
- About the Author (f_06): self-reported facts (assets under management up to 13 billion, an information ratio of 2.3 with an unnamed auditor, an SSRN ranking, a 2019 award, a 2011 to 2018 research fellowship). None is verified here. Do not repeat them without a public source.
- EULA (eula): a pointer to the publisher's licence page. The licence text is not in the file.
- Contents (ftoc): 22 chapters in five parts; appendices 16.A.1 to 16.A.4; Index; EULA; List of Tables (8 entries: 1.1, 1.2, 2.1, 5.1, 13.1, 14.1, 16.1, 17.1); List of Illustrations (92 entries, counted per chapter in section 4); a flat list of page labels that cannot be mapped to chapter starts.
- Part pages (p00 to p05): Preamble (only the chapter 1 title); Part 1 Data Analysis (chapters 2 to 5); Part 2 Modelling (6 to 9); Part 3 Backtesting (10 to 16); Part 4 Useful Financial Features (17 to 19); Part 5 High-Performance Computing Recipes (20 to 22).
- Index (b_01, about 22,000 characters; the file key says b_01 but the content is the Index): alphabetical, no page numbers, so entries cannot be mapped to pages. Sub-entries run together. Besides the chapter topics, it lists team and workflow terms (data curators, feature analysts, strategists, deployment team, factory plan) that chapter 1 explains.

## 3. Appendices and notes

- 16.A.1, correlation-based metric: an absolute-correlation distance, a metric on classes of series that are equal up to sign or shift after standardisation. Its scale factor is partly lost in the extraction.
- 16.A.2, inverse-variance allocation: for a diagonal covariance the minimum-variance fully invested portfolio is the inverse-variance one. For two assets the weight on asset one is V22 divided by (V11 plus V22). This matches the split used by the hierarchical method.
- 16.A.3, reproducing the numerical example: Snippet 16.4 is a cropped image: imports, the inverse-variance and cluster-variance helpers and half of the quasi-diagonal function; generateData is not in it. The data-generating process is not in the text, so the allocations in Table 16.1 cannot be reproduced from the book.
- 16.A.4, reproducing the Monte Carlo: Snippet 16.5 is an image of the imports and the opening of generateData only; the Monte Carlo body is not visible. The CLA solver is external (Bailey and Lopez de Prado 2013).
- Notes by chapter: ch1 notes 1 to 3 (Berkeley Lab, a gold statistics site, NERSC); ch3 note 1 (a fund that monitors analysts' state); ch6 notes 1 to 4 (external pages, one hedged); ch8 note 1 (a blog on random forests); ch9 notes 1 to 3 (scikit-learn metric pages, an SVC example, the log-loss definition); ch10 notes 1 to 2; ch13 notes 1 to 3 (note 1 credits Peter Carr; note 3 describes a three-barrier mesh); ch14 notes 1 to 3 (GIPS external flows; benchmark may default to zero); ch16 notes 1 to 2 (short journal version in 2016; scipy links); ch18 note 1 (use a holdings vector when the covariance comes from price changes); ch20 notes 1 to 4 (joblib, scikit-learn, pickling, a Heisenbug footnote); ch22 notes 1 to 4 (NERSC facility, HDF Group, a 2015 national computing plan, HPC4Manufacturing). Chapter 11 has one closing note with the author's research pages. Chapters 2, 4, 5, 7, 12, 15, 17, 19 and 21 have references or a bibliography and no numbered notes.

## 4. Figures and tables

- Figures per chapter (from ftoc, consistent with the chapter digests): ch2 3, ch3 2, ch4 3, ch5 5, ch6 3, ch7 3, ch8 4, ch9 2, ch10 3, ch11 2, ch12 2, ch13 25, ch14 3, ch15 3, ch16 8, ch17 3, ch18 2, ch19 3, ch20 2, ch21 1, ch22 10. Total 92. Chapter 1 has no figures.
- Every figure is an image absent from the extraction. The skill uses only figure values that the prose states. Read the printed book before quoting a figure.
- Tables: 1.1 (chapter groups against six challenges; column positions lost, so only the chapter groupings are reliable); 1.2 (ten pitfalls, section 6); 2.1 (data types and examples); 5.1 (ADF statistics for 87 futures; values absent); 13.1 (parameter grid for 25 heat maps); 14.1 (four degenerate classification cases); 16.1 (allocation comparison for CLA, HRP and IVP); 17.1 (flop counts for one ADF estimate).

## 5. Listings inventory

- Present: Snippet 5.3 (fixed-width fracdiff, getWeights_FFD as the weight helper and fracDiff_FFD as the application helper).
- Present in the listing image: Snippet 6.2 (three random-forest configurations: plain forest, bagged tree, bagged one-tree forest); the sequential-bootstrap forest is a prose item with no code.
- Flattened: Snippet 20.7 (mpPandasObj). Its helpers processJobs and processJobs_ are absent.
- Boxes, not code: Snippets 8.1, 11.1 and 14.5 are quoted statements.
- Every other snippet is a caption, a heading or a prose description. Chapters 1, 11, 12 and 22 have no listings.
- Own sketches: the digests cite tested sketches kept in a scratch folder (for example c03_1, c04_1, c05_2, c08_1, c09_1, c10_3, c11_1, c12_1, c13_2, c14_4, c16_1, c17_2, c18_1, c19_1, c20_2, c21_1, c22_1). They reproduce the prose formulas, not book code, and they are not shipped in this skill folder. Only scripts/purged_kfold.py and its test ship with the skill.

## 6. Topics outside the topic files

6.1 Chapter 1, production chain and portfolio lifecycle. Six stations: data curators, feature analysts, strategists, backtesters, the deployment team and portfolio oversight. A strategist must name the economic mechanism by which the strategy earns money from other participants. Features may come from a black box, but the strategy is a white-box experiment. The five lifecycle stages are in SKILL.md.

6.2 Chapter 1, Table 1.2, ten pitfalls and remedies:

| Pitfall | Remedy | Chapters |
|---|---|---|
| Sisyphus paradigm (siloed researchers, each with a full strategy) | research factory (meta-strategy paradigm) | 1 |
| Research through backtesting | feature importance first | 8 |
| Chronological sampling | volume or dollar clock | 2 |
| Integer differencing | fractional differencing | 5 |
| Fixed-horizon labels | triple barrier | 3 |
| Learning side and size together | meta-labelling | 3 |
| Weighting non-IID samples | uniqueness weights, sequential bootstrap | 4 |
| Cross-validation leakage | purging and embargo | 7, 9 |
| Walk-forward backtesting | combinatorial purged cross-validation | 11, 12 |
| Backtest overfitting | synthetic-data backtests, deflated Sharpe ratio | 10 to 16 |

6.3 Chapter 21, brute force and quantum framing. The book recasts a multi-horizon allocation as integer search: partitions of K capital units among N assets (a stars-and-bars count), signed weight vectors, and trajectories as H-fold products. The search is global only over its own grid, of granularity one over K, not over the continuous problem. The book argues that returns, costs and the Sharpe ratio make the problem non-convex. The count of signed vectors overcounts when entries are zero (for K = 6, N = 3: 224 naive, 146 distinct; own check c21_1). The quantum framing is overstated: a measurement returns one outcome, and the general speed-up for unstructured search is quadratic. The scope of the cited annealing study (Rosenberg et al. 2016) is unchecked.

6.4 Chapter 22, HPC and cloud case studies. Survey material with dated benchmarks (cloud tests from about 2010; cost studies from 2016 and 2017). Case results as printed: a streaming pipeline for supernova detection (a 3.8 percent error rate between transients and variable stars); blob tracking in fusion plasma (a few milliseconds per time step); a white-box peak-usage baseline (LTAP) fitted in-sample to the prior year; a C++ and MPI version of VPIN and a fragmentation index for flash-crash early warning, with speed-ups listed in section 9; a VPIN calibration whose parameters were chosen on the same 100 contracts used to report the gain; and a non-uniform FFT of natural gas futures showing a once-per-minute peak. That peak is read as time-weighted average price algorithms, which needs a null model (for example, timestamps shuffled within each minute) before the reading holds.

6.5 Chapter 19, section 19.7, microstructural information. The author proposes scoring a market maker's decision by the cumulative distribution of recent losses, with the flash crash of 6 May 2010 as the illustration. This is a proposal, not an established result. The sign convention in the digest is a reading of the printed definition.

## 7. Exercises

Exercise counts (chapter: count): 1: 8; 2: 5; 3: 5; 4: 7; 5: 6; 6: 5; 7: 5; 8: 5; 9: 6; 10: 7; 11: 5; 12: 5; 13: 6; 14: 7; 15: 6; 16: 5; 17: 5; 18: 5; 19: 12; 20: 6; 21: 5. Total 126. Chapter 22 has no exercises section; the contents list agrees (ftoc, c22). The book gives no answers, and the digests record subjects only. Chapter 4 exercise 4.6 and 4.7 extend the worked draw example of section 4.5.3 and can be checked by hand.

## 8. Numbers checked during this revision

Checked with a scratch script run under python -I -X utf8. None of these is run from the skill folder.

- C(16, 8) = 12,870. The book prints 12,780 (ch11).
- 1 - 1/e = 0.632, so the book's about-two-thirds wording is loose (ch4).
- At least one false positive in 20 independent tests at 5 percent: 0.64. The 50 percent point is about 13.5 tests and the 95 percent point about 58 (ch8).
- Symmetric bets for Sharpe 2 at precision 0.55: 396 a year. Precision for Sharpe 2 at 52 weekly bets: 0.6336 (ch15).
- 1 percent a month for 24 months is 12.68 percent a year over two years (ch14).
- Half-life 5 gives phi = 2^(-1/5) = 0.871 (ch13).
- Gaussian entropy: 1.4189 nats, which is 2.0471 bits (ch18).
- CPCV with N = 6 and k = 2: 15 splits and 5 paths, the path count equal to C(5, 1) (ch12).

## 9. Corrections and unresolved book statements

Each row gives the book statement, the digest finding and what the skill uses.

| Ch | Book statement | Digest finding | Skill uses |
|---|---|---|---|
| 1 | Table 1.1, Part column as extracted: chapters 2 to 5 in Part 1, 6 to 9 in Part 2, 10 to 16 in Part 3, 17 to 19 in Part 4, 20 to 22 in Part 5 (21 rows; no row for chapter 1) | the part pages agree with Table 1.1 | part pages |
| 1 | Chapter 21 is described as quantum algorithms (1.3.2.3) and as discrete methods (1.3.2.4) | both lines are the book's own roadmap. Section 21.1 sets the scope: discrete mathematics reformulated as integer optimisation, amenable to quantum or brute-force search (resolved 2026-11-15 from a direct EPUB read) | both roadmap readings; scope from chapter 21 |
| 2 | Fundamental data is indexed about 1.5 months early for one vendor | vendor example; no count of misaligned papers | as a vendor example |
| 4 | Random forests have no max_samples option | the digest's check of an installed scikit-learn 1.8.0 found RandomForestClassifier and BaggingClassifier both accept it | max_samples is available |
| 4 | 1 - e^-1 is about 2/3 | 0.632 | 0.632 |
| 6 | Boosting reduces both bias and variance | argued, not shown in the chapter | open |
| 11 | 12,780 combinations for S = 16 | C(16, 8) = 12,870 | 12,870 |
| 11 | scikit-learn has implemented a walk-forward timefolds method | the digest's check found no class of that name in 1.8.0; TimeSeriesSplit is the nearest | TimeSeriesSplit |
| 12 | Expected maximum bound printed as 2 log I in the extract | the printed bound is sqrt(2 log I) (EPUB formula markup, checked 2026-11-15); the extract lost the root | sqrt(2 log I), as printed |
| 12 | Variance of the mean of paths tends to zero as paths grow | it tends to rho times sigma squared; zero only if rho vanishes (own check: 0.30 at rho 0.3) | the rho limit |
| 13 | Equation 13.4 mean as extracted | simulation supports m(mu - P0)(1 - phi^t) | the recursion form |
| 13 | Equation 13.7 sigma-hat written as a variance | the printed sigma-hat is the square root of cov[xi-hat, xi-hat] (EPUB formula markup, checked 2026-11-15) | the square-root form, as printed |
| 14 | Annualised Sharpe factor | the printed factor is sqrt(a), a the average number of returns per year, under IID (EPUB formula markup, checked 2026-11-15) | sqrt(a), as printed |
| 14 | Annualised time-weighted return R = phi^(-y) - 1, y the years elapsed | the printed exponent is minus y (EPUB formula markup, checked 2026-11-15). As printed the expression does not annualise: a growing wealth factor gives a negative rate | the usual phi^(1/y) - 1, stated as our form |
| 14 | Deflated Sharpe expected maximum | about 1 percent off Monte Carlo at N = 100, V = 0.5 (1.789 against 1.771) | an approximation |
| 15 | Normal-approximation variance printed as p(1 - p) | own bootstrap needs the 1/m term (spread 0.0195 against 0.0198) | p(1 - p)/m |
| 15 | Precision 0.72 gives Sharpe 2 | exact root 0.7222; at 0.72 the Sharpe is 1.915 | rounding only |
| 16 | N(N+1)/2 IID observations give a non-singular covariance | rank is at most T - 1, so T of at least N + 1 is needed; N(N+1)/2 counts distinct entries | do not cite as invertibility |
| 16 | HRP improves the Sharpe of CLA by 31.3 percent | the figure is a volatility ratio at equal means; zero-mean series have zero Sharpe | not a Sharpe gain |
| 16 | HRP beats CLA and IVP out of sample in the Monte Carlo | not reproduced by own sketches; the book generator is absent | unresolved |
| 17 | Chu-Stinchcombe-White constant b = 4.6 | own Monte Carlo puts the 95 percent point near 1.69 for the stated normalisation; 4.6 never rejected in 180,000 null tests | check Homm and Breitung (2012) |
| 17 | Chow-type alternative written as delta > 1 | explosiveness is delta > 0 | typo |
| 17 | SADF cost summand g(N, T, tau) | the total reproduces only with g(N, t, tau) | typo |
| 18 | Gaussian entropy about 1.42 with base-2 logs elsewhere | natural-log value 1.4189 nats (2.0471 bits) | units are mixed |
| 18 | The Snippet 18.4 estimator is correct for alphabets of at least 10 letters | own run of the prose estimator gives 2.54 bits at K = 10 against 3.32 | do not repeat |
| 18 | Exercise 18.5 weights 1 - i/55 | sum to 9, not 1; (11 - i)/55 is a guess | check the printed book |
| 19 | Roll and Parkinson constants (Parkinson's constant shows as 8 over pi) | printed as c = sqrt(max{0, -cov}) (Roll) and k2 = sqrt(8/pi) with k1 = 4 log 2 (Parkinson); the Corwin-Schultz alpha and the Kyle roots are printed too (EPUB formula markup, checked 2026-11-15) | the roots as printed |
| 20 | Snippet 20.7 uses DataFrame.append and xrange | removed in pandas 2.0 and Python 3 | concat and range |
| 20 | Bound methods cannot be pickled | own test on CPython 3.12.8 round-trips a bound method of a picklable instance | check before writing registration code |
| 20 | Nested partition boundaries rounded per step | not the printed code: Snippet 20.6 rounds once after its recurrence, which ends at N in all 869 grid cases (own simulation); 83 cases have an empty part. A per-step rounded variant (our own) misses N in 225 cases | check part sizes; the printed form is the reference |
| 21 | 2^N signed vectors per partition | overcount when entries are zero | count distinct vectors |
| 22 | 720-fold VPIN speed-up | holds only if the 18-minute baseline is one contract (about 7.2 if it covers 100) | state the baseline |
| 22 | Ten times the data takes about 2.3 times as long | the printed timings have no one-times and ten-times pair at one core count; 1.78 and 6.57 divide times from different passages | cannot be checked from the text; do not repeat as verified |
| 22 | VPIN parameters lower false positives from 20 to 7 percent | chosen on the same contracts; no held-out test; Student t nu = 0.1 needs a check | in-sample |
| 22 | Cloud cost multipliers: 50 percent more (Holzman et al. 2017), 2 to 3 times more (National Academies 2016), 3 to 7 times less expensive for DOE centres (Magellan report), as much as seven times more (no citation) | Holzman (section 8) says "roughly 50% more expensive than dedicated well-utilized local resources"; the comparator is a Fermilab Tier-1 data centre, not HPC, and its cost is unpublished. National Academies Box 6.2 (p. 117) says "two to three times more expensive" for three-year reserved Amazon instances against Blue Waters; the box has no lease and hedges its result. The 3 to 7 figure is quoted by an HPCwire article (2012) and in Box 6.2 (p. 116); the primary report PDF was not read (fetch size limit). The seven-times figure has no source in the book | the multipliers with their scope named; the seven-times figure marked uncited |

Bibliography and reference problems, by chapter:

- ch1 and ch6: the entry Gareth, J. and the entry Gareth, Witten, Hastie and Tibshirani 2013 put the given name first; the author is probably Gareth James. Chapter 7 cites James et al. correctly. Hastie, Tibshirani and Friedman is dated 2016 in ch1 and ch6 and 2009 in ch7; check which printing. Easley, Lopez de Prado and O'Hara 2013 (ch1): check publisher and date.
- ch3: the Zbikowski entry is garbled; Dixon, Klabjan and Bang are listed as forthcoming.
- ch4: King and Zeng (2001) working-paper status; Efron (1983) title word looks misprinted.
- ch5: Johansen and Nielsen (2012, Econometrica) page range 2267 to 2732 looks wrong.
- ch6: the Kearns and Valiant (1989) and Schapire (1990) attributions are unchecked.
- ch14: Bennett et al. (2010) appears to be a satirical paper on multiple-comparison correction. Do not cite it as evidence. The GIPS standard cited is the 2010 version; check the current one.
- ch16: Calkin and Lopez de Prado (2015b) is cited but absent; the list has two 2014 entries.
- ch18: Easley, Lopez de Prado and O'Hara (2012a) has a page range that ends before it starts (1547 to 1493); Gao et al. (2008) lists Bienestock, probably Bienenstock; Easley, Engle, O'Hara and Wu (2008), Easley, Lopez de Prado and O'Hara (2011) and Gnedenko and Yelnik (2016) are listed but not cited in the body read; a legacy entropy-package link points to an archive that may not resolve.
- ch22: Snir (1988 in text, 1998 in list); Yelick (2010 in text, 2011 in list); Shoshami for Shoshani; Armburst for Armbrust; Yen (2009) for Yan; Abbot for Abbott; Ayachit has no year; the Magellan report year differs between text and list.
- ch11 bibliography lists the author's working papers and lectures; treat them as pointers only.

## 10. Open items

- Figure content: not checked (figures check dropped, 2026-11-15). Snippet bodies were read from their images on 2026-11-15 (95 listing images); Snippet 5.3 is text and Snippet 20.7 is flattened text.
- External facts the book states but the digests did not check: the 1968 NYSE closures and the Luddite history (ch1); gold tonnage (ch1); the 2014 Deutsche Bank white paper behind the seven sins (ch11); literature counts (ch2, ch3, ch5, ch19); vendor and market statistics (ch2, ch19, ch16); the dated cloud benchmarks (about 2010).
- Author biography facts (f_06) and the endorsements (f_01).
- The EULA text and the companion download mentioned in the copyright page.

## Revision 2026-11-14

This file did not exist when the revision started (the references folder held seven topic files and no coverage file), so it was created. Digest keys are given for each addition and correction.

Added:
- Chapter map of all 22 chapters with parts, sections, tables, exercise counts, listing status and topic-file routing (c01 to c22, ftoc, p01 to p05).
- Front matter and back matter: title, copyright, dedication, epigraph, endorsements, author page, EULA, contents, part pages and index (fcover, f_01 to f_06, eula, ftoc, p00 to p05, b_01).
- Appendices 16.A.1 to 16.A.4 and the notes by chapter (c16, c13, c14, c18, c20, c22, ftoc).
- Figure counts (92 in total, per chapter) and table list (ftoc, c02 to c22).
- Listing inventory: Snippet 5.3 present in text; 20.7 flattened; the other listings are images in the EPUB and were read on 2026-11-15 (95 images; 20.5, 20.6, 20.12 and 20.13 were added after the first pass). The image checks are recorded in the chapter files (c02 to c22).
- Chapter 1 pitfall table (Table 1.2) and the production and lifecycle summary (c01).
- Topics outside the topic files: brute-force and quantum framing (c21), HPC and cloud case studies (c22), the microstructural information proposal (c19).
- Exercise counts (c01 to c22; chapter 22 has none, confirmed in c22).
- Numbers checked in this revision (c04, c08, c11, c12, c13, c14, c15).
- Bibliography and reference problems by chapter (c01, c03, c04, c05, c06, c07, c14, c16, c18, c20, c22).

Corrected or flagged, against the book's own statements:
- Table 1.1 part grouping replaced by the part pages (c01, p03 to p05). The Part column of Table 1.1 is read in full from the extracted text (chapters 2 to 22). Its X-mark columns are lost in the extraction, so they are not used.
- Scikit-learn max_samples availability (c04).
- Count of 12,870 combinations (c11).
- Expected-maximum bound: the root is not visible in the extract, so the root form is marked as a reconstruction to check against the printed page, not as a printed error (c12). The variance limit is unchanged.
- Covariance invertibility count and the 31.3 percent claim (c16).
- Equation 13.4 mean and equation 13.7 root (c13).
- Gaussian entropy units and the Figure 18.1 claim (c18).
- Roll and Parkinson constants: the roots are not visible in the extract, so they are marked as reconstructions to check against the printed page. The 720-fold and 2.3-times statements are unchanged (c19, c22).
- The 4.6 constant and the Chow alternative (c17).
- Pickling restriction, append and xrange in Snippet 20.7 (c20).
- Quantum speed-up wording and the 2^N count (c21).
- Chapter 22 has no exercises (confirmed in c22). The ftoc note on section 1.2 is resolved as consistent with the chapter 1 text (c01, ftoc).

Fix round 1 (2026-11-14, adversarial defects):
- Law headings: Snippet 8.1 (chapter 8) is the first law, Snippet 11.1 (chapter 11) the second, and Snippet 14.5 (chapter 14) the third. All three headings are in the extract (c08, c11, c14). The earlier item saying only the third law was confirmed is withdrawn.
- Dedication: the printed wording names Borwein as the author's coauthor and friend. The earlier "not confirmed" note is withdrawn (f_04).
- Chapters 12 and 19: the missing roots are recorded as not verifiable from the extract, because it has no square-root glyph at all. The rows no longer call the printed book wrong (c12, c19, sections 9 and Revision).

Fix round 2 (2026-11-14, adversarial defects):
- Chapter 20 row and nested partitions: the count is restated with Python's round (225 of 869 cases not N: 136 short and 89 over). The earlier "199 of 836" and "short of N" wording were wrong, since 225 is the count of cases not at N and 89 of them overshoot (c20). Superseded 2026-11-15: the printed code rounds once and ends at N; the 225 figure is for a per-step variant.
- Chapter 22 row: the 2.3-times claim is not checkable from the printed timings (c22).
- Snippet 5.3 listing: the helpers are named as they appear in the extracted text (c05).

Still open: figure content (92 images, not read yet), and the printed-formula root checks in section 9 (rows 12, 13, 14 and 19), which the EPUB's formula markup now allows.

## Revision 2026-11-15

Closed:
- Snippet bodies: 95 listing images read against the digests; the skill references that cite them were corrected (weights-and-bootstrap, purged-cv-and-importance, data-and-labels, features-and-compute, clustering-and-structure, coverage). Snippets 20.5, 20.6, 20.12 and 20.13 were missing from the first extraction because their headings are upper case; they are now read.
- Chapter 21 scope (section 9, row 1): both roadmap lines are the book's own; section 21.1 sets the scope.
- Chapter 22 cost multipliers (section 9, new row 22): the 50 percent figure is roughly, comparing with a local data centre rather than HPC; the 2 to 3 times figure is for a three-year reserved configuration against Blue Waters (not a lease); the 3 to 7 times figure is confirmed secondarily; the seven-times figure has no source in the book.

- Printed-formula roots (section 9, rows 12, 13, 14 and 19): checked against the EPUB formula markup. The annualised time-weighted return is printed with the exponent minus y, which does not annualise (row 14).

Corrected:
- Nested partitions (Snippet 20.6): the printed code rounds once after the recurrence, so its last boundary is N in all 869 grid cases (own simulation, 83 cases with an empty part). The 225-case figure from the earlier pass belongs to a per-step rounding variant, which is ours and not the printed code.

Still open: none in scope. Figure content is not checked (figures check dropped, 2026-11-15). Printed-formula roots: checked for rows 12, 13, 14 and 19 (EPUB formula markup, checked 2026-11-15).
