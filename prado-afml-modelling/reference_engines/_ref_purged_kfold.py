"""Small, self-contained helpers for leak-aware modelling on overlapping labels.

Implemented from scratch (numpy only):
  * purged_kfold        k contiguous test folds, purge by label overlap, embargo after each fold
  * concurrency, avg_uniqueness, uniqueness_weights
  * circular_shift_max_null   family-wise null for the best of N signals

Conventions: labels are described by integer bar positions. t0[i] is the bar where
observation i starts, t1[i] the bar where its label is resolved (t1 >= t0). Rows must
be in time order of t0. Nothing here shuffles.

Run `python purged_kfold.py` to execute the self-test.

Revision 2026-11-14: uniqueness_weights raises ValueError when every attributed weight
is zero (it previously returned NaN with a RuntimeWarning). The self-test gained a
hand-checked purge and embargo case and a pairwise-overlap oracle over 200 random
cases, so it no longer checks the hull and embargo arithmetic only against itself.
"""
from __future__ import annotations

import numpy as np


# ----------------------------------------------------------------------------
# Purged k-fold with embargo
# ----------------------------------------------------------------------------
def purged_kfold(t0, t1, k=5, embargo_frac=0.01, n_bars=None):
    """Yield (train_idx, test_idx) over observation positions.

    A training row is dropped when its label span [t0, t1] touches the span of the
    test fold, and when it starts within `embargo` bars after the test span ends.
    The embargo is ceil(embargo_frac * n_bars) bars; n_bars defaults to max(t1)+1.
    """
    t0 = np.asarray(t0, dtype=np.int64)
    t1 = np.asarray(t1, dtype=np.int64)
    if t0.shape != t1.shape or np.any(t1 < t0):
        raise ValueError("t0 and t1 must match and satisfy t1 >= t0")
    if np.any(np.diff(t0) < 0):
        raise ValueError("rows must be sorted by t0")
    n = len(t0)
    if not 2 <= k <= n:
        raise ValueError("need 2 <= k <= n")
    n_bars = int(t1.max()) + 1 if n_bars is None else int(n_bars)
    h = int(np.ceil(embargo_frac * n_bars))
    everyone = np.arange(n)
    for test in np.array_split(everyone, k):
        lo, hi = t0[test].min(), t1[test].max()
        train = np.setdiff1d(everyone, test)
        s, e = t0[train], t1[train]
        overlap = (e >= lo) & (s <= hi)           # any intersection with [lo, hi]
        embargoed = (s > hi) & (s <= hi + h)      # start just after the test span
        yield train[~(overlap | embargoed)], test


# ----------------------------------------------------------------------------
# Uniqueness of overlapping labels
# ----------------------------------------------------------------------------
def concurrency(t0, t1, n_bars):
    """Number of labels alive at each bar (difference-array count)."""
    d = np.zeros(n_bars + 1)
    np.add.at(d, np.asarray(t0), 1)
    np.add.at(d, np.asarray(t1) + 1, -1)
    return np.cumsum(d)[:n_bars]


def avg_uniqueness(t0, t1, n_bars):
    """Mean of 1/concurrency over each label's own life. In (0, 1]."""
    c = concurrency(t0, t1, n_bars)
    inv = np.divide(1.0, c, out=np.zeros_like(c), where=c > 0)
    cum = np.concatenate([[0.0], np.cumsum(inv)])
    t0 = np.asarray(t0)
    t1 = np.asarray(t1)
    return (cum[t1 + 1] - cum[t0]) / (t1 - t0 + 1)


def uniqueness_weights(t0, t1, n_bars, log_ret=None):
    """Sample weights summing to n. Uniqueness only, or return attribution if log_ret
    (per-bar log returns) is given: |sum over life of ret_t / concurrency_t|."""
    if log_ret is None:
        w = avg_uniqueness(t0, t1, n_bars)
    else:
        c = concurrency(t0, t1, n_bars)
        share = np.divide(np.asarray(log_ret, float), c, out=np.zeros(n_bars), where=c > 0)
        cum = np.concatenate([[0.0], np.cumsum(share)])
        w = np.abs(cum[np.asarray(t1) + 1] - cum[np.asarray(t0)])
    total = w.sum()
    if not total > 0:
        raise ValueError("all attributed weights are zero; sample weights are undefined")
    return w * len(w) / total


# ----------------------------------------------------------------------------
# Family-wise max-null by circular shift
# ----------------------------------------------------------------------------
def _sharpe_cols(x):
    sd = x.std(axis=0, ddof=1)
    return np.where(sd > 0, x.mean(axis=0) / np.where(sd > 0, sd, 1.0), 0.0)


def circular_shift_max_null(signals, returns, n_draws=999, min_shift=None, seed=0):
    """Family-wise test for the best of N signals against one return series.

    stat_j = Sharpe of (signal_j * return) per period. Null: signal timing has no
    relation to returns. Each draw shifts the return series circularly by a random
    offset (one offset for all signals, so the signals keep their cross-correlation
    and each series keeps its autocorrelation), recomputes all N stats and keeps the
    maximum. Returns dict with observed stats, per-signal family-wise p-values and
    the null maxima.
    """
    S = np.asarray(signals, float)
    r = np.asarray(returns, float)
    if S.ndim == 1:
        S = S[:, None]
    T = len(r)
    if S.shape[0] != T:
        raise ValueError("signals and returns need the same length")
    min_shift = max(1, T // 20) if min_shift is None else int(min_shift)
    if 2 * min_shift >= T:
        raise ValueError("series too short for this min_shift")
    rng = np.random.default_rng(seed)
    obs = _sharpe_cols(S * r[:, None])
    null_max = np.empty(n_draws)
    for b in range(n_draws):
        shift = int(rng.integers(min_shift, T - min_shift + 1))
        null_max[b] = _sharpe_cols(S * np.roll(r, shift)[:, None]).max()
    p = (1 + (null_max[None, :] >= obs[:, None]).sum(axis=1)) / (n_draws + 1)
    return {"observed": obs, "p_familywise": p, "null_max": null_max}


# ----------------------------------------------------------------------------
# Self-test
# ----------------------------------------------------------------------------
def _self_test():
    rng = np.random.default_rng(1)

    # 1. purged k-fold: no overlap with test span, no embargo violation, full coverage
    n = 300
    t0 = np.arange(n)
    t1 = t0 + rng.integers(0, 15, n)
    n_bars = int(t1.max()) + 1
    emb = 0.02
    h = int(np.ceil(emb * n_bars))
    seen = []
    for tr, te in purged_kfold(t0, t1, k=5, embargo_frac=emb, n_bars=n_bars):
        lo, hi = t0[te].min(), t1[te].max()
        assert not np.any((t1[tr] >= lo) & (t0[tr] <= hi)), "purge failed"
        assert not np.any((t0[tr] > hi) & (t0[tr] <= hi + h)), "embargo failed"
        assert len(tr) < n - len(te), "expected some rows removed"
        seen.append(te)
    assert np.array_equal(np.sort(np.concatenate(seen)), np.arange(n)), "coverage"
    # with no overlap and no embargo nothing is removed
    for tr, te in purged_kfold(np.arange(50), np.arange(50), k=5, embargo_frac=0.0):
        assert len(tr) + len(te) == 50

    # 1b. hand-checked case, worked out by hand and independent of the hull arithmetic:
    # labels [i, i] for i = 0..9, two folds, embargo 2 bars (0.2 of 10 bars).
    # Fold 1 tests 0..4 (span 0..4); training 5..9 is purged of nothing, and the
    # embargo removes starts 5 and 6, leaving 7, 8, 9. Fold 2 tests 5..9; training
    # 0..4 ends before the test starts and is kept whole.
    got = [(tr.tolist(), te.tolist())
           for tr, te in purged_kfold(np.arange(10), np.arange(10), k=2, embargo_frac=0.2, n_bars=10)]
    assert got[0] == ([7, 8, 9], [0, 1, 2, 3, 4]), got
    assert got[1] == ([0, 1, 2, 3, 4], [5, 6, 7, 8, 9]), got

    # 1c. pairwise oracle on 200 random cases: every kept training label must be disjoint
    # from every test label, and must not start within h bars after the test span ends
    rng2 = np.random.default_rng(2026)
    for case in range(200):
        n_c = int(rng2.integers(8, 60))
        starts = np.sort(rng2.integers(0, 80, n_c))
        ends = starts + rng2.integers(0, 12, n_c)
        k_c = int(rng2.integers(2, min(6, n_c) + 1))
        emb_c = float(rng2.choice([0.0, 0.02, 0.1, 0.25]))
        nb = int(ends.max()) + 1
        hc = int(np.ceil(emb_c * nb))
        covered = []
        for tr, te in purged_kfold(starts, ends, k=k_c, embargo_frac=emb_c, n_bars=nb):
            covered.append(te)
            for i in tr:
                for j in te:
                    assert not (starts[i] <= ends[j] and starts[j] <= ends[i]), ("pairwise overlap kept", case)
            hi_test = max(int(ends[j]) for j in te)
            for i in tr:
                assert not (hi_test < starts[i] <= hi_test + hc), ("embargo violated", case)
        assert np.array_equal(np.sort(np.concatenate(covered)), np.arange(n_c)), ("coverage", case)

    # 2. uniqueness: hand-checkable case (labels over bars 0-3, 2-4, 4-6; 7 bars)
    u = avg_uniqueness([0, 2, 4], [3, 4, 6], 7)
    assert np.allclose(u, [(1 + 1 + .5 + .5) / 4, (.5 + .5 + .5) / 3, (.5 + 1 + 1) / 3]), u
    assert np.allclose(avg_uniqueness([0, 5], [2, 7], 8), 1.0)         # disjoint
    w = uniqueness_weights(t0, t1, n_bars)
    assert abs(w.sum() - n) < 1e-9 and np.all(w > 0)
    wr = uniqueness_weights([0, 2, 4], [3, 4, 6], 7, log_ret=np.full(7, 0.01))
    assert abs(wr.sum() - 3) < 1e-9
    try:
        uniqueness_weights([0, 2, 4], [3, 4, 6], 7, log_ret=np.zeros(7))
    except ValueError:
        pass
    else:
        raise AssertionError("all-zero returns must raise ValueError")

    # 3. family-wise null: noise should rarely pass, a planted signal should
    T, N, reps, hits = 1000, 20, 20, 0
    for i in range(reps):
        g = np.random.default_rng(100 + i)
        ret = g.normal(size=T)
        sig = np.sign(g.normal(size=(T, N)))
        res = circular_shift_max_null(sig, ret, n_draws=199, seed=i)
        hits += res["p_familywise"].min() < 0.05
    assert hits <= 3, f"family-wise false positives too frequent: {hits}/{reps}"
    g = np.random.default_rng(7)
    ret = g.normal(size=T)
    sig = np.sign(g.normal(size=(T, N)))
    sig[:, 3] = np.sign(ret + 0.5 * g.normal(size=T))                    # planted
    res = circular_shift_max_null(sig, ret, n_draws=499, seed=0)
    assert res["p_familywise"].argmin() == 3 and res["p_familywise"][3] < 0.01
    print(f"all tests passed (noise family rejections {hits}/{reps})")


if __name__ == "__main__":
    _self_test()
