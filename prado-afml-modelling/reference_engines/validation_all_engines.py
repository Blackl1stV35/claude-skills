"""Validation engines: ensembles, purged cross-validation, feature importance, tuning, CPCV.

Method source: Lopez de Prado, Advances in Financial Machine Learning (chapters 6 to 8, 9 and 12).
All code here is our own. Labels span an interval [t0, t1] of bar positions, so every
cross-validation in this module purges training rows whose spans touch a test span and
applies an embargo after each test span.
"""
from __future__ import annotations

import itertools
import warnings
from math import comb

import numpy as np
import pandas as pd
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from . import base

HORIZON = 10
FEATS = ["ret_1", "ret_lag1", "ret_lag2", "mom_5", "mom_10", "mom_20", "vol_10", "vol_20"]
_EPS = 1e-6


# --------------------------------------------------------------------------- data
def _dataset(ctx, horizon: int = HORIZON, min_rows: int = 150):
    """Features known at bar t, label = sign of the forward `horizon`-bar log return.
    Returns None when there is not enough usable data."""
    try:
        close = ctx.prices["close"].astype(float)
    except Exception:
        return None
    close = close[close > 0].dropna()
    n = len(close)
    if n < min_rows + horizon + 30:
        return None
    lc = np.log(close.to_numpy())
    lr = pd.Series(np.r_[np.nan, np.diff(lc)])
    lcs = pd.Series(lc)
    f = pd.DataFrame({
        "ret_1": lr,
        "ret_lag1": lr.shift(1),
        "ret_lag2": lr.shift(2),
        "mom_5": lcs.diff(5),
        "mom_10": lcs.diff(10),
        "mom_20": lcs.diff(20),
        "vol_10": lr.rolling(10).std(),
        "vol_20": lr.rolling(20).std(),
    })
    fwd = pd.Series(lc).shift(-horizon) - pd.Series(lc)
    ok = f.notna().all(axis=1) & fwd.notna()
    pos = np.flatnonzero(ok.to_numpy())
    if len(pos) < min_rows:
        return None
    X = f.iloc[pos].reset_index(drop=True)
    y = (fwd.iloc[pos].to_numpy() > 0).astype(int)
    t0 = pos.astype(np.int64)
    t1 = t0 + horizon
    w = _uniqueness(t0, t1, n)
    return {"X": X, "y": y, "t0": t0, "t1": t1, "n_bars": n, "w": w * len(w) / w.sum(),
            "dates": close.index[pos], "lr": lr.to_numpy()}


# ------------------------------------------------------------- uniqueness, purging
def _concurrency(t0, t1, n_bars):
    d = np.zeros(n_bars + 2)
    np.add.at(d, t0, 1.0)
    np.add.at(d, t1 + 1, -1.0)
    return np.cumsum(d)[:n_bars]


def _uniqueness(t0, t1, n_bars):
    """Average of 1/concurrency over each label's own span; always in (0, 1]."""
    t0 = np.asarray(t0, dtype=np.int64)
    t1 = np.minimum(np.asarray(t1, dtype=np.int64), n_bars - 1)
    c = _concurrency(t0, t1, n_bars)
    inv = np.divide(1.0, c, out=np.zeros_like(c), where=c > 0)
    cum = np.concatenate([[0.0], np.cumsum(inv)])
    return (cum[t1 + 1] - cum[t0]) / (t1 - t0 + 1)


def _purge_mask(t0, t1, test_groups, embargo_bars):
    """Boolean mask over rows: True where a row may be used for training."""
    keep = np.ones(len(t0), dtype=bool)
    for g in test_groups:
        lo, hi = t0[g].min(), t1[g].max()
        overlap = (t1 >= lo) & (t0 <= hi)
        embargoed = (t0 > hi) & (t0 <= hi + embargo_bars)
        keep &= ~(overlap | embargoed)
    in_test = np.zeros(len(t0), dtype=bool)
    for g in test_groups:
        in_test[g] = True
    return keep & ~in_test


def _kfold(t0, t1, k, embargo_frac=0.01, n_bars=None, purge=True):
    """Yield (train_idx, test_idx) over contiguous test folds. purge=False gives plain k-fold."""
    n = len(t0)
    n_bars = int(t1.max()) + 1 if n_bars is None else int(n_bars)
    h = int(np.ceil(embargo_frac * n_bars))
    folds = np.array_split(np.arange(n), k)
    for test in folds:
        if purge:
            train = np.flatnonzero(_purge_mask(t0, t1, [test], h))
        else:
            train = np.setdiff1d(np.arange(n), test)
        yield train, test


# --------------------------------------------------------------- models and scores
def _p1(model, X):
    p = model.predict_proba(X)
    cls = list(model.classes_)
    if 1 in cls:
        return p[:, cls.index(1)]
    return np.zeros(len(X))


def _wacc(y, p, w):
    return float(np.sum(w * ((p >= 0.5).astype(int) == y)) / np.sum(w))


def _wnll(y, p, w):
    p = np.clip(p, _EPS, 1 - _EPS)
    return float(-np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) / np.sum(w))


class _ScaledLR:
    """Logistic regression with train-only standardisation."""

    def __init__(self, C, seed):
        self.C, self.seed = C, seed

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=float)
        self.mu_, self.sd_ = X.mean(axis=0), X.std(axis=0) + 1e-12
        self.m_ = LogisticRegression(C=self.C, max_iter=200, random_state=self.seed)
        self.m_.fit((X - self.mu_) / self.sd_, y, sample_weight=sample_weight)
        self.classes_ = self.m_.classes_
        return self

    def predict_proba(self, X):
        return self.m_.predict_proba((np.asarray(X, dtype=float) - self.mu_) / self.sd_)


def _cv_score(make, X, y, w, t0, t1, n_bars, k=5, embargo=0.01, purge=True, metric="acc"):
    """Mean over folds of the sample-weighted metric. Returns None when no fold could be scored."""
    Xv = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
    out = []
    for tr, te in _kfold(t0, t1, k, embargo, n_bars, purge):
        if len(tr) < 20 or len(te) < 2:
            continue
        m = make()
        m.fit(Xv[tr], y[tr], sample_weight=w[tr])
        p = _p1(m, Xv[te])
        out.append(_wacc(y[te], p, w[te]) if metric == "acc" else -_wnll(y[te], p, w[te]))
    return float(np.mean(out)) if out else None


def _nodata(why: str):
    return base.result(notes=[f"not enough data: {why}"])


def _no_warn():
    warnings.filterwarnings("ignore")


# --------------------------------------------------------------------- 6 ensembles
@base.engine("ensembles", "Ensembles on overlapping labels", "AFML ch. 6", "validation",
             "Single tree, uniqueness-capped bagging and a balanced random forest, scored with purged k-fold.",
             {"n_estimators": 50, "k": 5})
def run_ensembles(ctx, n_estimators=50, k=5):
    _no_warn()
    d = _dataset(ctx)
    if d is None:
        return _nodata("need about 200 daily bars")
    X, y, w, t0, t1, nb = d["X"], d["y"], d["w"], d["t0"], d["t1"], d["n_bars"]
    n_estimators, k = int(n_estimators), int(k)
    avg_u = float(np.mean(_uniqueness(t0, t1, nb)))
    seed = int(ctx.seed)
    models = {
        "Single decision tree": lambda: DecisionTreeClassifier(random_state=seed),
        "Bagging, samples capped at mean uniqueness": lambda: BaggingClassifier(
            DecisionTreeClassifier(random_state=seed, max_features=1), n_estimators=n_estimators,
            max_samples=float(np.clip(avg_u, 0.01, 1.0)), random_state=seed, n_jobs=1),
        "Random forest, balanced subsample": lambda: RandomForestClassifier(
            n_estimators=n_estimators, max_features=1, min_samples_leaf=5,
            class_weight="balanced_subsample", random_state=seed, n_jobs=1),
    }
    rows, scores = [], {}
    for name, make in models.items():
        s = _cv_score(make, X, y, w, t0, t1, nb, k=k, metric="acc")
        scores[name] = s
        rows.append([name, base.num(s)])
    if all(v is None for v in scores.values()):
        return _nodata("no usable folds")
    best = max((v, n) for n, v in scores.items() if v is not None)[1]
    return base.result(
        headline=[["Mean label uniqueness", avg_u], ["Best model", best],
                  ["Best purged accuracy", scores[best]], ["Labels", len(y)]],
        charts=[base.line("Purged accuracy by model", [r[0] for r in rows],
                          {"Weighted accuracy": [r[1] for r in rows]}, kind="bar")],
        table={"columns": ["model", "score"], "rows": rows},
        notes=[f"Labels are the sign of the forward {HORIZON}-bar return, so neighbouring labels share bars; "
               "each model is scored with purged k-fold and an embargo, with rows weighted by uniqueness.",
               "Overlap makes naive bagging overfit: bootstrap draws are near copies of each other, so the bag "
               "behaves like one deep tree. Capping the sample size at mean uniqueness limits that.",
               "Read the scores against 0.5; on this kind of data a gap of a point or two is noise, "
               "and the book would ask for a deflated test before trusting any of it."])


# --------------------------------------------------------------------- 7 purged_cv
@base.engine("purged_cv", "Purged k-fold versus plain k-fold", "AFML ch. 7", "validation",
             "Leakage test: score against k with and without purging and embargo.",
             {"embargo": 0.01})
def run_purged_cv(ctx, embargo=0.01):
    _no_warn()
    d = _dataset(ctx)
    if d is None:
        return _nodata("need about 200 daily bars")
    X, y, w, t0, t1, nb = d["X"], d["y"], d["w"], d["t0"], d["t1"], d["n_bars"]
    seed = int(ctx.seed)
    make = lambda: RandomForestClassifier(n_estimators=30, min_samples_leaf=2, max_features=3,
                                          random_state=seed, n_jobs=1)
    ks = [3, 5, 10, 20]
    pur, plain = [], []
    for k in ks:
        pur.append(_cv_score(make, X, y, w, t0, t1, nb, k=k, embargo=float(embargo), purge=True))
        plain.append(_cv_score(make, X, y, w, t0, t1, nb, k=k, embargo=0.0, purge=False))
    if any(v is None for v in pur + plain):
        return _nodata("no usable folds")
    gap = [a - b for a, b in zip(plain, pur)]
    return base.result(
        headline=[["Purged score at k=5", pur[1]], ["Plain score at k=5", plain[1]],
                  ["Leakage gap at k=20", gap[-1]], ["Labels", len(y)]],
        charts=[base.line("Weighted accuracy against number of folds", [f"k={k}" for k in ks],
                          {"Purged with embargo": pur, "Plain k-fold": plain})],
        table={"columns": ["k", "purged", "plain", "gap"],
               "rows": [[k, a, b, c] for k, a, b, c in zip(ks, pur, plain, gap)]},
        notes=[f"Features are lagged returns and volatility known at bar t; the label is the sign of the forward "
               f"{HORIZON}-bar return, so each label spans {HORIZON} bars. Purged folds drop training rows whose "
               "span touches the test span and add an embargo after it; plain folds do not.",
               "If the plain score sits above the purged score and the gap grows with k, the difference is leakage "
               "from overlapping labels, not skill.",
               "Neither score proves an edge; the purged one is only the honest baseline to compare against."])


# --------------------------------------------------------------------- 8 importance
@base.engine("importance", "Feature importance: MDI, MDA, SFI", "AFML ch. 8", "validation",
             "Three importance methods on engineered features plus two pure-noise columns.",
             {"k": 5})
def run_importance(ctx, k=5):
    _no_warn()
    d = _dataset(ctx)
    if d is None:
        return _nodata("need about 200 daily bars")
    X, y, w, t0, t1, nb = d["X"].copy(), d["y"], d["w"], d["t0"], d["t1"], d["n_bars"]
    seed, k = int(ctx.seed), int(k)
    rng = np.random.default_rng(seed + 11)
    X["noise_1"] = rng.normal(size=len(X))
    X["noise_2"] = rng.normal(size=len(X))
    cols = list(X.columns)
    Xv = X.to_numpy()
    make = lambda: RandomForestClassifier(n_estimators=60, min_samples_leaf=5, max_features=3,
                                          random_state=seed, n_jobs=1)
    # MDI on the full sample
    full = make().fit(Xv, y, sample_weight=w)
    mdi = full.feature_importances_
    # MDA: drop in neg log loss when one column is shuffled in the test fold
    mda_acc = np.zeros(len(cols))
    nf = 0
    for tr, te in _kfold(t0, t1, k, 0.01, nb, True):
        if len(tr) < 20 or len(te) < 5:
            continue
        m = make().fit(Xv[tr], y[tr], sample_weight=w[tr])
        base_s = -_wnll(y[te], _p1(m, Xv[te]), w[te])
        for j in range(len(cols)):
            Xp = Xv[te].copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            mda_acc[j] += base_s - (-_wnll(y[te], _p1(m, Xp), w[te]))
        nf += 1
    if nf == 0:
        return _nodata("no usable folds")
    mda = mda_acc / nf
    # SFI: each feature alone
    sfi = np.zeros(len(cols))
    for j in range(len(cols)):
        mk = lambda: RandomForestClassifier(n_estimators=30, min_samples_leaf=10, max_features=1,
                                            random_state=seed, n_jobs=1)
        s = _cv_score(mk, Xv[:, [j]], y, w, t0, t1, nb, k=k, metric="nll")
        sfi[j] = s if s is not None else np.nan
    sfi = np.nan_to_num(sfi, nan=float(np.nanmin(sfi)) if np.isfinite(sfi).any() else 0.0)

    def ranks(v):
        order = np.argsort(-v, kind="stable")
        r = np.empty(len(v), dtype=int)
        r[order] = np.arange(1, len(v) + 1)
        return r

    rk = {"MDI": ranks(mdi), "MDA": ranks(mda), "SFI": ranks(sfi)}
    ni = [cols.index("noise_1"), cols.index("noise_2")]
    last = {m: bool(set(r[ni]) == {len(cols) - 1, len(cols)}) for m, r in rk.items()}
    head = [[f"Noise ranked last ({m})", "yes" if last[m] else "no"] for m in ("MDI", "MDA", "SFI")]
    head.append(["Best noise rank (MDI, MDA, SFI)", " / ".join(str(int(rk[m][ni].min())) for m in ("MDI", "MDA", "SFI"))])
    rows = [[cols[j], mdi[j], mda[j], sfi[j], int(rk["MDI"][j]), int(rk["MDA"][j]), int(rk["SFI"][j])]
            for j in range(len(cols))]
    return base.result(
        headline=head,
        charts=[base.line("Mean decrease in impurity by feature", cols, {"MDI": mdi}, kind="bar"),
                base.line("Permutation importance by feature", cols, {"MDA": mda}, kind="bar")],
        table={"columns": ["feature", "MDI", "MDA", "SFI", "MDI rank", "MDA rank", "SFI rank"], "rows": rows},
        notes=["Eight engineered features plus two columns of pure noise were scored three ways: impurity decrease on "
               "the full sample (MDI), permutation loss under purged k-fold (MDA) and each feature fitted alone (SFI).",
               "A sound method should put both noise columns at the bottom; MDI is the one most likely to fail "
               "because it is computed in sample.",
               "Importance says what the model used, not that it predicts; with overlapping labels and few rows "
               "the ranks are unstable, so rerun with other seeds before reading anything into them."])


# --------------------------------------------------------------------- 9 tuning
@base.engine("tuning", "Randomized search with purged CV", "AFML ch. 9", "validation",
             "Log-uniform draws of logistic regression C, scored by purged weighted neg log loss.",
             {"n_iter": 20, "k": 5})
def run_tuning(ctx, n_iter=20, k=5):
    _no_warn()
    d = _dataset(ctx)
    if d is None:
        return _nodata("need about 200 daily bars")
    X, y, w, t0, t1, nb = d["X"], d["y"], d["w"], d["t0"], d["t1"], d["n_bars"]
    n_iter, k, seed = max(1, int(n_iter)), int(k), int(ctx.seed)
    rng = np.random.default_rng(seed + 29)
    cs = np.exp(rng.uniform(np.log(1e-3), np.log(1e2), n_iter))
    scores = []
    for c in cs:
        s = _cv_score(lambda c=c: _ScaledLR(float(c), seed), X, y, w, t0, t1, nb, k=k, metric="nll")
        scores.append(s)
    if any(s is None for s in scores):
        return _nodata("no usable folds")
    best = int(np.argmax(scores))
    running = np.maximum.accumulate(scores)
    return base.result(
        headline=[["Best C", cs[best]], ["Best purged score (neg log loss)", scores[best]],
                  ["Trials", n_iter], ["Worst score", min(scores)]],
        charts=[base.line("Score per trial", [str(i + 1) for i in range(n_iter)],
                          {"Trial score": scores, "Best so far": running})],
        table={"columns": ["trial", "C", "score"],
               "rows": [[i + 1, cs[i], scores[i]] for i in range(n_iter)]},
        notes=["Logistic regression C was drawn log-uniformly between 0.001 and 100 for each trial, "
               "and every draw was scored by purged k-fold weighted negative log loss.",
               f"Higher is better. Chance for a balanced label is about {-np.log(2):.3f}; scores near that mean "
               "no setting found signal.",
               f"The best of {n_iter} trials is optimistic by construction; the book would deflate it by the number "
               "of trials, so quote the trial count whenever the best score is quoted."])


# --------------------------------------------------------------------- 10 cpcv
def _cpcv_splits(t0, t1, n_groups, k_test, embargo_bars):
    n = len(t0)
    groups = np.array_split(np.arange(n), n_groups)
    for combo in itertools.combinations(range(n_groups), k_test):
        tg = [groups[g] for g in combo]
        train = np.flatnonzero(_purge_mask(t0, t1, tg, embargo_bars))
        yield combo, train, groups


@base.engine("cpcv", "Combinatorial purged cross-validation", "AFML ch. 12", "validation",
             "All C(N,k) purged splits recombined into backtest paths and their Sharpe ratios.",
             {"n_groups": 6, "k_test": 2})
def run_cpcv(ctx, n_groups=6, k_test=2):
    _no_warn()
    n_groups, k_test = int(n_groups), int(k_test)
    try:
        close = ctx.prices["close"].astype(float)
        close = close[close > 0].dropna()
    except Exception:
        return _nodata("no close prices")
    lookback = 20
    if n_groups < 3 or not 1 <= k_test < n_groups or len(close) < 120:
        return _nodata("need about 120 bars and 1 <= k_test < n_groups, n_groups >= 3")
    lc = np.log(close.to_numpy())
    n = len(lc)
    pos = np.arange(lookback, n - 1)
    mom = lc[pos] - lc[pos - lookback]
    sig = np.sign(mom)
    ret = lc[pos + 1] - lc[pos]
    gross = sig * ret                    # momentum pnl per observation, fixed in advance
    t0, t1 = pos.astype(np.int64), pos.astype(np.int64) + 1
    if len(pos) < n_groups * 5:
        return _nodata("too few observations per group")
    h = int(np.ceil(0.01 * n))
    splits = list(_cpcv_splits(t0, t1, n_groups, k_test, h))
    n_paths = comb(n_groups - 1, k_test - 1)
    per_group: dict[int, list[tuple[int, int]]] = {g: [] for g in range(n_groups)}
    direction = []
    for si, (combo, train, groups) in enumerate(splits):
        # the only fitted choice: momentum or its reverse, picked on the purged training rows
        direction.append(1.0 if (len(train) == 0 or gross[train].mean() >= 0) else -1.0)
        for g in combo:
            per_group[g].append(si)
    groups = splits[0][2]
    sharpes, paths = [], []
    for p in range(n_paths):
        parts = [direction[per_group[g][p]] * gross[groups[g]] for g in range(n_groups)]
        r = np.concatenate(parts)
        paths.append(r)
        sd = r.std(ddof=1)
        sharpes.append(float(r.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0)
    s = np.array(sharpes)
    return base.result(
        headline=[["Backtest paths", n_paths], ["Splits", len(splits)], ["Mean path Sharpe", float(s.mean())],
                  ["Spread of path Sharpe", float(s.std(ddof=1)) if len(s) > 1 else 0.0],
                  ["Paths with negative Sharpe", int((s < 0).sum())]],
        charts=[base.line("Sharpe ratio by backtest path", [f"Path {i + 1}" for i in range(n_paths)],
                          {"Annualised Sharpe": s}, kind="bar")],
        table={"columns": ["path", "sharpe"], "rows": [[i + 1, float(v)] for i, v in enumerate(s)]},
        notes=[f"The signal is the sign of the {lookback}-bar return, fixed before looking; the only fitted choice is "
               f"whether to follow it or reverse it, picked on purged training rows. The {n_groups} groups give "
               f"{len(splits)} splits with {k_test} test groups each, recombined into {n_paths} paths.",
               "A single walk-forward is one path, so its Sharpe is one draw from the spread shown here.",
               "A wide spread means the result depends on the market path; the book would also want the probability of "
               "backtest overfitting and a deflated Sharpe before any claim of skill."])
