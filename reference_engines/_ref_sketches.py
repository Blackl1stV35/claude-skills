"""Own sketches for chapters 2 to 6 of Advances in Financial Machine Learning.

Each function implements a method as the chapters describe it in prose. The book's
code listings were absent from the extracted text, so nothing here is copied from it.
Uses numpy, pandas and scipy only.   Run with:  python -I -X utf8 labels_weights_sketches.py

Revision 2026-11-14: attributed_weights now takes the absolute value of the signed sum of
r_t / c_t over each label's span (chapter 4.6), not the sum of |r_t| / c_t, which gave
different weights for the same labels. It raises ValueError when all weights are zero
(it previously returned NaN). The chapter 4 check now reproduces a two-label case with
equal weights [1, 1]; the old definition gave [1.75, 0.25].
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import binom


# ------------------------------------------------------------------ chapter 2
def as_of_join(times, facts):
    """Latest value public at each time. facts has columns release_time, value."""
    left = pd.DataFrame({"t": pd.to_datetime(times)}).sort_values("t")
    right = facts[["release_time", "value"]].sort_values("release_time")
    merged = pd.merge_asof(left, right, left_on="t", right_on="release_time",
                           direction="backward")
    return merged.set_index("t")["value"]


def tick_rule(prices, b0=1):
    """Sign of each price change; an unchanged price repeats the previous sign."""
    p = np.asarray(prices, dtype=float)
    out = np.empty(len(p) - 1, dtype=int)
    last = b0
    for i in range(1, len(p)):
        dp = p[i] - p[i - 1]
        if dp != 0:
            last = 1 if dp > 0 else -1
        out[i - 1] = last
    return out


def cusum_events(x, h):
    """Symmetric CUSUM. Fires when max(S+, -S-) reaches h and resets the accumulator
    that fired. The text does not settle whether the other accumulator also resets."""
    s_pos, s_neg, events = 0.0, 0.0, []
    for t, v in pd.Series(x).items():
        s_pos = max(0.0, s_pos + v)
        s_neg = min(0.0, s_neg + v)
        if s_pos >= h:
            s_pos = 0.0
            events.append(t)
        elif -s_neg >= h:
            s_neg = 0.0
            events.append(t)
    return pd.Index(events)


# ------------------------------------------------------------------ chapter 3
def first_touch(prices, t0, trgt, ptsl, h, side=None, vertical="sign"):
    """Triple-barrier outcome for the event starting at bar t0. Returns (t1, label).
    ptsl = (upper, lower) factors, 0 disables a barrier; h = vertical barrier in bars.
    side None gives labels in {-1, 0, 1}; side +1 or -1 gives meta-labels in {0, 1}.
    The meta-label rule at expiry is my choice: a positive side-adjusted return gives 1."""
    up_f, dn_f = ptsl
    s = 1.0 if side is None else float(side)
    upper = up_f * trgt if up_f > 0 else np.inf
    lower = -dn_f * trgt if dn_f > 0 else -np.inf
    last = min(t0 + h, len(prices) - 1)
    p0 = prices[t0]
    for t in range(t0 + 1, last + 1):
        r = s * (prices[t] / p0 - 1.0)
        if r >= upper or r <= lower:
            hit_upper = r >= upper
            if side is None:
                return t, (1 if hit_upper else -1)
            return t, (1 if hit_upper else 0)
    r = s * (prices[last] / p0 - 1.0)
    if vertical == "zero":
        lab = 0
    elif side is None:
        lab = int(np.sign(r))
    else:
        lab = 1 if r > 0 else 0
    return last, lab


def drop_rare(labels, min_pct):
    """Keep-mask. Repeatedly removes the rarest class while its share is below min_pct
    and more than two classes remain (one reading of the text)."""
    labels = np.asarray(labels)
    keep = np.ones(len(labels), dtype=bool)
    while True:
        vals, cnt = np.unique(labels[keep], return_counts=True)
        if len(vals) <= 2:
            break
        freq = cnt / cnt.sum()
        i = int(np.argmin(freq))
        if freq[i] >= min_pct:
            break
        keep &= labels != vals[i]
    return keep


def zero_share_fixed_tau(sigma, tau=1e-2, n=200_000, seed=0):
    """Share of zero labels from a fixed threshold tau on Gaussian bars (my check)."""
    r = np.random.default_rng(seed).normal(0.0, sigma, n)
    lab = np.where(r > tau, 1, np.where(r < -tau, -1, 0))
    return float(np.mean(lab == 0))


# ------------------------------------------------------------------ chapter 4
def concurrency_and_uniqueness(ind):
    """ind: bars x labels 0/1 matrix. Returns concurrency per bar and average uniqueness per label."""
    ind = np.asarray(ind, dtype=float)
    c = ind.sum(axis=1)
    u = np.divide(ind, c[:, None], out=np.zeros_like(ind), where=c[:, None] > 0)
    return c, u.sum(axis=0) / ind.sum(axis=0)


def next_draw_probs(ind, drawn):
    """Sequential bootstrap: probability of each label for the next draw, given the
    label indices already drawn (repeats allowed). With nothing drawn the draw is uniform."""
    ind = np.asarray(ind, dtype=float)
    covered = ind[:, list(drawn)].sum(axis=1) if len(drawn) else np.zeros(ind.shape[0])
    scores = np.array([np.mean(1.0 / (1.0 + covered[ind[:, j] > 0]))
                       for j in range(ind.shape[1])])
    return scores / scores.sum()


def _sample_avg_uniqueness(rows):
    """rows: items x bars 0/1 matrix for one drawn sample (repeats allowed)."""
    c = rows.sum(axis=0)
    u = np.where(rows > 0, 1.0 / np.maximum(c, 1e-12), 0.0)
    return float(np.mean(u.sum(axis=1) / rows.sum(axis=1)))


def bootstrap_comparison(n_iter=3000, seed=1, n_items=10, n_bars=100, max_span=5):
    """Average uniqueness of standard and sequential bootstrap samples, with a random-span
    generator of my own (the book's generator is not available)."""
    rng = np.random.default_rng(seed)
    std_vals, seq_vals = [], []
    for _ in range(n_iter):
        starts = rng.integers(0, n_bars, n_items)
        spans = rng.integers(1, max_span + 1, n_items)
        ends = np.minimum(starts + spans, n_bars - 1)
        ind = np.zeros((n_items, n_bars))
        for i in range(n_items):
            ind[i, starts[i]:ends[i] + 1] = 1.0
        std_vals.append(_sample_avg_uniqueness(ind[rng.integers(0, n_items, n_items)]))
        drawn = []
        for _ in range(n_items):
            p = next_draw_probs(ind.T, drawn)
            drawn.append(int(rng.choice(n_items, p=p)))
        seq_vals.append(_sample_avg_uniqueness(ind[drawn]))
    std_vals, seq_vals = np.array(std_vals), np.array(seq_vals)
    test = stats.ttest_ind(seq_vals, std_vals, equal_var=False, alternative="greater")
    return {"std_median": float(np.median(std_vals)), "seq_median": float(np.median(seq_vals)),
            "std_mean": float(std_vals.mean()), "seq_mean": float(seq_vals.mean()),
            "p_value": float(test.pvalue)}


def attributed_weights(ind, rets):
    """Label weight = |sum over its span of r_t / c_t|, rescaled to sum to the number of
    labels. ind is labels x bars, rets are per-bar returns, c_t is the concurrency at bar t.
    Raises ValueError when every weight is zero."""
    ind = np.asarray(ind, dtype=float)
    rets = np.asarray(rets, dtype=float)
    c = ind.sum(axis=0)
    share = np.divide(rets, c, out=np.zeros_like(rets), where=c > 0)
    w = np.abs(ind @ share)
    total = w.sum()
    if not total > 0:
        raise ValueError("all attributed weights are zero; weights are undefined")
    return w * ind.shape[0] / total


def decay_factors(x, total, c):
    """Piecewise-linear decay d(x) on [0, total] with d(total) = 1, for c in (-1, 1]."""
    x = np.asarray(x, dtype=float)
    if c >= 0:
        a, b = c, (1.0 - c) / total
    else:
        b = 1.0 / ((1.0 + c) * total)
        a = b * c * total
    return np.maximum(0.0, a + b * x)


# ------------------------------------------------------------------ chapter 5
def ffd_weights(d, tol=1e-5, max_terms=1_000_000):
    """Weights w_0, w_1, ... of (1 - B)^d, cut where |w| first falls below tol."""
    w = [1.0]
    while len(w) < max_terms:
        nxt = -w[-1] * (d - len(w) + 1) / len(w)
        if abs(nxt) < tol:
            return np.array(w)
        w.append(nxt)
    raise RuntimeError("weights did not fall below tol")


def usable_width(d, tol=1e-5):
    """Number of lags used beyond the current value, i.e. the warm-up length."""
    return len(ffd_weights(d, tol)) - 1


def ffd(series, d, tol=1e-5):
    """Fixed-width fractional difference. Forward fill uses past values only. The first
    usable_width(d, tol) outputs are NaN."""
    s = pd.Series(series)
    x = s.astype(float).ffill().to_numpy()
    w = ffd_weights(d, tol)[::-1]          # oldest lag first; the last entry is w_0
    L = len(w)
    out = np.full(len(x), np.nan)
    for t in range(L - 1, len(x)):
        window = x[t - L + 1: t + 1]
        if not np.isnan(window).any():
            out[t] = float(w @ window)
    return pd.Series(out, index=s.index, name=s.name)


# ------------------------------------------------------------------ chapter 6
def bagged_variance(n, rho, sigma2=1.0):
    """Variance of the average of n estimators with common variance and mean correlation rho."""
    return sigma2 * (rho + (1.0 - rho) / n)


def majority_correct_prob(n, p, k):
    """P(X > n/k) for X ~ Binomial(n, p): the correct label gets more than n/k votes."""
    return float(binom.sf(np.floor(n / k), n, p))


# ------------------------------------------------------------------ self-checks
def _check_chapter_2_and_3():
    facts = pd.DataFrame({"release_time": pd.to_datetime(["2020-01-10", "2020-03-01"]),
                          "value": [1.0, 2.0]})
    times = pd.to_datetime(["2020-01-05", "2020-01-10", "2020-02-01", "2020-03-15"])
    got = as_of_join(times, facts).to_numpy()
    assert np.isnan(got[0]) and got[1] == 1.0 and got[2] == 1.0 and got[3] == 2.0
    assert list(tick_rule([100, 101, 101, 100.5, 100.5, 102])) == [1, 1, -1, -1, 1]
    assert list(cusum_events([0.02] * 9, 0.05)) == [2, 5, 8]
    assert len(cusum_events([0.03, -0.03] * 10, 0.05)) == 0
    assert list(cusum_events([-0.06], 0.05)) == [0]
    assert first_touch(np.array([100.0, 97.0, 110.0, 111.0]), 0, 0.02, (1, 1), 3) == (1, -1)
    p = np.array([100.0, 105.0, 101.0, 99.5])
    assert first_touch(p, 0, 0.02, (0, 1), 3) == (3, -1)
    assert first_touch(p, 0, 0.02, (0, 1), 3, vertical="zero") == (3, 0)
    assert first_touch(np.array([100.0, 103.0, 104.0]), 0, 0.02, (1, 1), 2) == (1, 1)
    assert first_touch(np.array([100.0, 97.0]), 0, 0.02, (1, 1), 1, side=-1) == (1, 1)
    assert first_touch(np.array([100.0, 103.0]), 0, 0.02, (1, 1), 1, side=-1) == (1, 0)
    p = np.array([100.0, 100.5, 100.2])
    assert first_touch(p, 0, 0.02, (1, 1), 2, side=1) == (2, 1)
    assert first_touch(p, 0, 0.02, (1, 1), 2, side=-1) == (2, 0)
    assert drop_rare([1] * 50 + [0] * 45 + [-1] * 3 + [2] * 2, 0.05).sum() == 95
    assert zero_share_fixed_tau(1e-4) > 0.999
    assert abs(zero_share_fixed_tau(1e-2) - 0.681) < 0.01
    print("chapters 2 and 3 checks: OK")


def _check_chapter_4():
    ind = np.array([[1, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]], float)
    c, avg = concurrency_and_uniqueness(ind)
    assert np.allclose(c, [1, 1, 2, 1, 1, 1]) and np.allclose(avg, [5 / 6, 0.75, 1.0])
    for i in range(3):                                   # harmonic-mean identity
        cs = c[ind[:, i] > 0]
        assert np.isclose(avg[i], 1.0 / (len(cs) / np.sum(1.0 / cs)))
    assert np.allclose(next_draw_probs(ind, [1]), [5 / 14, 3 / 14, 6 / 14])
    assert np.allclose(next_draw_probs(ind, []), [1 / 3, 1 / 3, 1 / 3])
    res = bootstrap_comparison()
    assert res["seq_median"] > res["std_median"]
    print("bootstrap comparison (own generator, 3000 iterations):",
          {k: (float("%.2g" % v) if k == "p_value" else round(v, 3)) for k, v in res.items()})
    ind4 = np.zeros((4, 12))
    for i, (s0, s1) in enumerate([(0, 3), (2, 5), (6, 9), (8, 11)]):
        ind4[i, s0:s1 + 1] = 1.0
    w = attributed_weights(ind4, np.linspace(-0.01, 0.02, 12))
    assert np.isclose(w.sum(), 4.0)
    # two labels on the same bars: A on bars 0 to 3, B on bar 0; returns +, -, +, -
    # c = [2, 1, 1, 1]. A: |0.005 - 0.01 + 0.01 - 0.01| = 0.005, B: |0.005| = 0.005, so [1, 1]
    ind_rep = np.array([[1, 1, 1, 1], [1, 0, 0, 0]], float)
    w_rep = attributed_weights(ind_rep, np.array([0.01, -0.01, 0.01, -0.01]))
    assert np.allclose(w_rep, [1.0, 1.0]), w_rep
    try:
        attributed_weights(ind_rep, np.zeros(4))
    except ValueError:
        pass
    else:
        raise AssertionError("all-zero returns must raise ValueError")
    cc = ind4.sum(axis=0)
    total = np.cumsum([np.mean(1.0 / cc[ind4[i] > 0]) for i in range(4)])[-1]
    for c_val in (1.0, 0.75, 0.5, 0.0, -0.25, -0.5):
        assert np.isclose(decay_factors(np.array([total]), total, c_val)[0], 1.0)
    assert np.isclose(decay_factors(np.array([0.0]), total, 0.5)[0], 0.5)
    assert np.isclose(decay_factors(np.array([0.0]), total, 0.0)[0], 0.0)
    assert np.isclose(decay_factors(np.array([0.5 * total]), total, -0.5)[0], 0.0)
    print("chapter 4 checks: OK")


def _check_chapter_5():
    w04 = ffd_weights(0.4)
    assert np.all(w04[1:] < 0) and np.all(w04[1:] > -1)
    w15 = ffd_weights(1.5)
    assert w15[1] < -1 and np.all(w15[2:] > 0)
    assert np.allclose(ffd_weights(1.0), [1, -1]) and np.allclose(ffd_weights(0.0), [1])
    rng = np.random.default_rng(12345)
    n = 4000
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    level = pd.Series(np.cumsum(rng.normal(size=n)), index=idx, name="log_price")
    fd1 = ffd(level, 1.0)
    assert np.isnan(fd1.iloc[0])
    assert np.allclose(fd1.iloc[1:].to_numpy(), level.diff().iloc[1:].to_numpy())
    assert np.allclose(ffd(level, 0.0).to_numpy(), level.to_numpy())
    fd04 = ffd(level, 0.4)
    width = usable_width(0.4)
    assert width == 1457 and fd04.isna().sum() == width
    t = width + 100
    manual = sum(w04[j] * level.iloc[t - j] for j in range(width + 1))
    assert abs(manual - fd04.iloc[t]) < 1e-9
    widths = [usable_width(d) for d in (0.2, 0.4, 0.6, 0.8, 1.0)]
    assert widths == [3381, 1457, 589, 227, 1]
    both = pd.concat([fd04, level], axis=1).dropna()
    corr_fd = np.corrcoef(both.iloc[:, 0], both.iloc[:, 1])[0, 1]
    dif = level.diff().dropna()
    corr_diff = np.corrcoef(dif, level.loc[dif.index])[0, 1]
    assert corr_fd > 0.5 and corr_fd > abs(corr_diff)
    print("chapter 5 checks: OK; warm-up widths at tol 1e-5 for d = 0.2, 0.4, 0.6, 0.8, 1.0:", widths)
    print("corr(level, FFD d=0.4) = %.3f ; corr(level, first difference) = %.3f" % (corr_fd, corr_diff))


def _check_chapter_6():
    rng = np.random.default_rng(7)
    rho = 0.3
    for m in (5, 10, 30):
        cov = np.full((m, m), rho)
        np.fill_diagonal(cov, 1.0)
        z = rng.standard_normal((200_000, m)) @ np.linalg.cholesky(cov).T
        emp = float(z.mean(axis=1).var())
        assert abs(emp - bagged_variance(m, rho)) / bagged_variance(m, rho) < 0.02
    expected = {0.40: [0.618, 0.844, 0.975, 1.000], 0.30: [0.350, 0.316, 0.158, 0.011]}
    for p_val, vals in expected.items():
        for nn, v in zip((10, 50, 200, 1000), vals):
            assert abs(majority_correct_prob(nn, p_val, 3) - v) < 0.002
    print("chapter 6 checks: OK")


def main():
    _check_chapter_2_and_3()
    _check_chapter_4()
    _check_chapter_5()
    _check_chapter_6()
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
