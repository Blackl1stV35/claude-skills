"""Data and label engines (bars, event filter, triple barrier, sample weights, fractional differentiation).

The method source is Lopez de Prado, Advances in Financial Machine Learning, chapters 2 to 5. Everything
here is our own implementation, written from the ideas in prose. Engines never raise on short input and
return a result with a "not enough data" note instead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import base
from .base import engine, line, num, result

GROUP = "data_labels"


def _nodata(why: str) -> dict:
    return result(notes=[f"not enough data: {why}."])


def _clean_prices(ctx) -> pd.DataFrame | None:
    p = getattr(ctx, "prices", None)
    if p is None or len(p) == 0 or "close" not in p:
        return None
    p = p.copy()
    if "volume" not in p:
        p["volume"] = 1.0
    p = p[np.isfinite(p["close"]) & (p["close"] > 0)]
    p["volume"] = p["volume"].fillna(0.0).clip(lower=0.0)
    return p if len(p) else None


def _f(v, default):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float(default)


def _jb(r: np.ndarray) -> tuple[float | None, float | None]:
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    if len(r) < 8 or np.std(r) == 0:
        return None, None
    res = stats.jarque_bera(r)
    return num(res.statistic), num(res.pvalue)


# ------------------------------------------------------------------ shared building blocks
def _cusum_positions(x: np.ndarray, h: float) -> list[int]:
    """Symmetric CUSUM on a return array. Returns positions in x where the filter fires."""
    s_pos = s_neg = 0.0
    out = []
    for i, v in enumerate(x):
        s_pos = max(0.0, s_pos + v)
        s_neg = min(0.0, s_neg + v)
        if s_pos >= h:
            s_pos = 0.0
            out.append(i)
        elif -s_neg >= h:
            s_neg = 0.0
            out.append(i)
    return out


def _auto_h(r: np.ndarray) -> float:
    return 2.0 * float(np.std(r, ddof=1)) if len(r) > 2 else 0.0


def _barrier_events(close: np.ndarray, pt: float, sl: float, horizon: int, vol_span: int,
                    min_ret: float, h: float | None = None) -> dict | None:
    """Triple-barrier labels at cusum events. Positions refer to the close array.

    Target at each event is the EWM volatility of log returns known at the event bar. Events whose vertical
    barrier would fall past the last bar are dropped, so every label is resolved.
    """
    n = len(close)
    logp = np.log(close)
    r = np.diff(logp)                                     # r[i] is the move from bar i to bar i+1
    if len(r) < 30 or horizon < 1:
        return None
    vol = pd.Series(r).ewm(span=max(2, int(vol_span)), min_periods=min(10, max(2, int(vol_span)))).std().to_numpy()
    hh = _auto_h(r) if not h else h
    if not hh > 0:
        return None
    # event at return position i means the bar i+1 is the decision bar
    ev = [i + 1 for i in _cusum_positions(r, hh)]
    t0s, t1s, labs, rets, trg, sides, metas = [], [], [], [], [], [], []
    for t0 in ev:
        if t0 + horizon > n - 1:
            continue
        tv = vol[t0 - 1]                                  # volatility through the decision bar
        if not np.isfinite(tv) or tv <= 0 or tv < min_ret:
            continue
        up = pt * tv if pt > 0 else np.inf
        dn = -sl * tv if sl > 0 else -np.inf
        p0 = close[t0]
        end = t0 + horizon
        path = close[t0 + 1:end + 1] / p0 - 1.0
        hit = np.where((path >= up) | (path <= dn))[0]
        if len(hit):
            k = int(hit[0])
            t1 = t0 + 1 + k
            lab = 1 if path[k] >= up else -1
        else:
            k = len(path) - 1
            t1 = end
            lab = 0
        # meta label: trailing 20-bar return sets the side, available at t0 only
        side = 0
        meta = None
        if t0 >= 20:
            tr = close[t0] / close[t0 - 20] - 1.0
            side = int(np.sign(tr))
        if side != 0:
            sp = side * path
            sh = np.where((sp >= up) | (sp <= dn))[0]
            if len(sh):
                meta = 1 if sp[int(sh[0])] >= up else 0
            else:
                meta = 1 if sp[-1] > 0 else 0
        t0s.append(t0)
        t1s.append(t1)
        labs.append(lab)
        rets.append(path[k])
        trg.append(tv)
        sides.append(side)
        metas.append(-1 if meta is None else meta)
    if not t0s:
        return None
    return {"t0": np.array(t0s), "t1": np.array(t1s), "label": np.array(labs), "ret": np.array(rets),
            "trgt": np.array(trg), "side": np.array(sides), "meta": np.array(metas), "h": hh}


def _concurrency(t0: np.ndarray, t1: np.ndarray, n_bars: int) -> np.ndarray:
    d = np.zeros(n_bars + 1)
    np.add.at(d, t0, 1.0)
    np.add.at(d, t1 + 1, -1.0)
    return np.cumsum(d)[:n_bars]


def _avg_uniqueness(t0: np.ndarray, t1: np.ndarray, n_bars: int) -> np.ndarray:
    c = _concurrency(t0, t1, n_bars)
    inv = np.divide(1.0, c, out=np.zeros_like(c), where=c > 0)
    cum = np.concatenate([[0.0], np.cumsum(inv)])
    return (cum[t1 + 1] - cum[t0]) / (t1 - t0 + 1)


def _attributed_weights(t0, t1, n_bars, log_ret) -> np.ndarray:
    c = _concurrency(t0, t1, n_bars)
    share = np.divide(np.asarray(log_ret, float), c, out=np.zeros(n_bars), where=c > 0)
    cum = np.concatenate([[0.0], np.cumsum(share)])
    w = np.abs(cum[t1 + 1] - cum[t0])
    total = w.sum()
    if not total > 0:
        raise ValueError("all weights are zero")
    return w * len(w) / total


def _sample_uniqueness(rows: np.ndarray) -> float:
    c = rows.sum(axis=0)
    u = np.divide(rows, c[None, :], out=np.zeros_like(rows), where=c[None, :] > 0)
    return float(np.mean(u.sum(axis=1) / rows.sum(axis=1)))


def _sequential_draw(ind: np.ndarray, n_pick: int, rng: np.random.Generator) -> list[int]:
    """Sequential bootstrap: each draw favours labels whose bars are least covered by labels drawn so far."""
    m, b = ind.shape
    length = ind.sum(axis=1)
    covered = np.zeros(b)
    drawn = []
    for _ in range(n_pick):
        scores = (ind @ (1.0 / (1.0 + covered))) / length
        cdf = np.cumsum(scores / scores.sum())
        j = min(int(np.searchsorted(cdf, rng.random())), m - 1)
        drawn.append(j)
        covered += ind[j]
    return drawn


# ------------------------------------------------------------------ 1 bars
@engine("bars", "Dollar, volume and tick bars", "Ch. 2", GROUP,
        "Rebuilds the series on activity-based bars and compares return normality with time bars.",
        {"kind": "dollar", "size": 0})
def run_bars(ctx, kind="dollar", size=0):
    try:
        p = _clean_prices(ctx)
        if p is None or len(p) < 40:
            return _nodata("need at least 40 bars")
        kind = str(kind).lower()
        if kind not in ("dollar", "volume", "tick"):
            return _nodata(f"unknown bar kind {kind}")
        close = p["close"].to_numpy(float)
        if kind == "dollar":
            metric = close * p["volume"].to_numpy(float)
        elif kind == "volume":
            metric = p["volume"].to_numpy(float)
        else:
            metric = np.ones(len(p))
        total = float(metric.sum())
        if not total > 0:
            return _nodata("no volume to build bars from")
        size = _f(size, 0)
        if not size > 0:
            size = total / 200.0
            if kind == "tick":
                size = max(1.0, round(size))
        bucket = np.floor(np.cumsum(metric) / size).astype(int)
        keep = np.r_[bucket[1:] != bucket[:-1], True]      # last observation of each bucket closes the bar
        bar_close = close[keep]
        bar_time = p.index[keep]
        if len(bar_close) < 10:
            return _nodata("bar size too large, fewer than 10 bars result")
        r_time = np.diff(np.log(close))
        r_bar = np.diff(np.log(bar_close))
        jb_t, _ = _jb(r_time)
        jb_b, _ = _jb(r_bar)
        days = pd.Index(bar_time.normalize()).nunique() if hasattr(bar_time, "normalize") else len(bar_time)
        intraday = days < len(p.index.normalize().unique()) or len(p.index.normalize().unique()) < len(p)
        head = [["Bar kind", kind], ["Bar size", size], ["Bars built", int(len(bar_close))],
                ["Time bars in", int(len(close))],
                ["Mean bars per day", (len(bar_close) / days) if intraday and days else None],
                ["Jarque-Bera, time bars", jb_t], ["Jarque-Bera, new bars", jb_b],
                ["Excess kurtosis, time bars", num(stats.kurtosis(r_time))],
                ["Excess kurtosis, new bars", num(stats.kurtosis(r_bar))]]
        chart = line(f"Close of {kind} bars", bar_time, {"Close": bar_close})
        better = (jb_b is not None and jb_t is not None and jb_b < jb_t)
        notes = [f"Built {kind} bars by closing a bar each time the running total of {kind} activity crossed {size:.6g}, "
                 f"then compared the Jarque-Bera statistic of log returns for time bars and the new bars; lower is closer to normal.",
                 ("The new bars came out closer to normal than time bars on this sample." if better else
                  "The new bars did not come out closer to normal than time bars on this sample."),
                 "Caution: the book's claim rests on high-frequency data, and on daily bars with a few hundred points the statistic "
                 "is noisy, so treat one comparison as weak evidence."]
        return result(head, [chart], None, notes)
    except Exception as e:  # never raise on degenerate input
        return _nodata(f"bars could not be built ({type(e).__name__})")


# ------------------------------------------------------------------ 2 cusum
@engine("cusum", "CUSUM event filter", "Ch. 2", GROUP,
        "Samples bars only when the cumulative return drifts by more than a threshold.",
        {"h": 0})
def run_cusum(ctx, h=0):
    try:
        p = _clean_prices(ctx)
        if p is None or len(p) < 40:
            return _nodata("need at least 40 bars")
        close = p["close"].to_numpy(float)
        r = np.diff(np.log(close))
        h = _f(h, 0)
        if not h > 0:
            h = _auto_h(r)
        if not h > 0:
            return _nodata("returns have no variation")
        pos = _cusum_positions(r, h)
        times = p.index[np.array(pos, dtype=int) + 1] if pos else p.index[:0]
        months = pd.period_range(p.index[0], p.index[-1], freq="M")
        cnt = pd.Series(1, index=times.to_period("M")).groupby(level=0).sum().reindex(months, fill_value=0) \
            if len(times) else pd.Series(0, index=months)
        head = [["Threshold h", h], ["Events", int(len(pos))], ["Share of bars sampled", len(pos) / len(r)],
                ["Bars scanned", int(len(r))]]
        charts = [line("Close price", p.index, {"Close": close}),
                  line("CUSUM events per month", [str(m) for m in months], {"Events": cnt.to_numpy()}, kind="bar")]
        notes = ["Ran a symmetric CUSUM filter on log return changes: it fires when the running up or down drift reaches the threshold "
                 "(by default twice the standard deviation of daily returns) and then restarts, so quiet stretches produce few samples.",
                 f"The filter picked {len(pos)} of {len(r)} bars; read the monthly bars for where the market was active.",
                 "Caution: the event filter only chooses where to sample, it is not a signal, and a threshold tuned to give a nice event count is a hidden choice to log."]
        return result(head, charts, None, notes)
    except Exception as e:
        return _nodata(f"events could not be computed ({type(e).__name__})")


# ------------------------------------------------------------------ 3 triple barrier
@engine("triple_barrier", "Triple-barrier labels", "Ch. 3", GROUP,
        "Labels CUSUM events by the first touch of a profit, stop or time barrier, plus a meta-label summary.",
        {"pt": 1.0, "sl": 1.0, "horizon": 10, "vol_span": 50, "min_ret": 0.0})
def run_triple_barrier(ctx, pt=1.0, sl=1.0, horizon=10, vol_span=50, min_ret=0.0):
    try:
        p = _clean_prices(ctx)
        if p is None or len(p) < 80:
            return _nodata("need at least 80 bars")
        ev = _barrier_events(p["close"].to_numpy(float), _f(pt, 1), _f(sl, 1), int(_f(horizon, 10)),
                             int(_f(vol_span, 50)), _f(min_ret, 0))
        if ev is None or len(ev["t0"]) < 5:
            return _nodata("fewer than 5 resolved events")
        lab = ev["label"]
        held = ev["t1"] - ev["t0"]
        m = ev["meta"][ev["meta"] >= 0]
        prec = float(m.mean()) if len(m) else None
        head = [["Events labelled", int(len(lab))], ["Label -1 (stop)", int((lab == -1).sum())],
                ["Label 0 (time out)", int((lab == 0).sum())], ["Label 1 (profit)", int((lab == 1).sum())],
                ["Mean holding time, bars", float(held.mean())],
                ["Meta-label events", int(len(m))], ["Meta precision, always acting", prec],
                ["Meta recall, always acting", 1.0 if len(m) and m.sum() > 0 else (0.0 if len(m) else None)]]
        idx = p.index
        last = np.arange(len(lab))[-15:]
        rows = [[str(idx[ev["t0"][i]])[:10], str(idx[ev["t1"][i]])[:10], int(ev["side"][i]),
                 float(ev["ret"][i]), int(lab[i]), int(held[i]),
                 (None if ev["meta"][i] < 0 else int(ev["meta"][i]))] for i in last]
        table = {"columns": ["Start", "End", "Side (trailing 20 bars)", "Return", "Label", "Bars held", "Side won"], "rows": rows}
        notes = [f"Labelled each CUSUM event by which barrier the price touched first: profit at {_f(pt, 1):g} times the EWM volatility, "
                 f"stop at {_f(sl, 1):g} times it, or a time limit of {int(_f(horizon, 10))} bars (label 0). Volatility is read at the event bar, so nothing looks ahead.",
                 "For the meta-label the side is the sign of the trailing 20-bar return and the binary label says whether that side won; "
                 "always acting has recall of 1 by construction, so only precision carries information, and a precision near one half means no edge.",
                 "Caution: labels span several bars and overlap, so any model trained on them needs purging and uniqueness weights, and the barrier multiples are tunable choices."]
        return result(head, [], table, notes)
    except Exception as e:
        return _nodata(f"labels could not be computed ({type(e).__name__})")


# ------------------------------------------------------------------ 4 weights
@engine("weights", "Concurrency and sample weights", "Ch. 4", GROUP,
        "Measures how much triple-barrier labels overlap and compares standard with sequential bootstrap.",
        {"n_draw": 200})
def run_weights(ctx, n_draw=200):
    try:
        p = _clean_prices(ctx)
        if p is None or len(p) < 80:
            return _nodata("need at least 80 bars")
        close = p["close"].to_numpy(float)
        ev = _barrier_events(close, 1.0, 1.0, 10, 50, 0.0)
        if ev is None or len(ev["t0"]) < 8:
            return _nodata("fewer than 8 resolved events")
        n = len(close)
        t0, t1 = ev["t0"], ev["t1"]
        conc = _concurrency(t0, t1, n)
        uni = _avg_uniqueness(t0, t1, n)
        logret = np.r_[0.0, np.diff(np.log(close))]
        try:
            w_ret = _attributed_weights(t0, t1, n, logret)
        except ValueError:
            w_ret = None
        w_uni = uni * len(uni) / uni.sum()
        # bootstrap comparison on the most recent labels, which keeps the sequential draw affordable
        m = min(len(t0), 80)
        s0, s1 = t0[-m:], t1[-m:]
        lo, hi = int(s0.min()), int(s1.max())
        ind = np.zeros((m, hi - lo + 1))
        for i in range(m):
            ind[i, s0[i] - lo:s1[i] - lo + 1] = 1.0
        reps = max(1, min(int(_f(n_draw, 200)), 1000))
        rng = np.random.default_rng(ctx.seed)
        std_u, seq_u = [], []
        for _ in range(reps):
            std_u.append(_sample_uniqueness(ind[rng.integers(0, m, m)]))
            seq_u.append(_sample_uniqueness(ind[_sequential_draw(ind, m, rng)]))
        std_u, seq_u = np.array(std_u), np.array(seq_u)
        head = [["Events", int(len(t0))], ["Mean concurrency over event life", float(np.mean([conc[a:b + 1].mean() for a, b in zip(t0, t1)]))],
                ["Max concurrency", float(conc.max())],
                ["Mean average uniqueness", float(uni.mean())], ["Min average uniqueness", float(uni.min())],
                ["Max average uniqueness", float(uni.max())],
                ["Uniqueness weight sum", float(w_uni.sum())],
                ["Return and uniqueness weight sum", None if w_ret is None else float(w_ret.sum())],
                ["Largest return weight", None if w_ret is None else float(w_ret.max())],
                ["Bootstrap labels used", int(m)], ["Bootstrap repeats", int(reps)],
                ["Standard bootstrap uniqueness", float(std_u.mean())],
                ["Sequential bootstrap uniqueness", float(seq_u.mean())]]
        chart = line("Concurrent labels over time", p.index, {"Labels alive": conc})
        notes = ["Counted how many labels are alive at each bar, turned that into each label's average uniqueness (between 0 and 1), "
                 "and built weights from uniqueness and from return attribution, each scaled to sum to the number of events.",
                 f"Drew {reps} bootstrap samples of the latest {m} labels, once uniformly and once sequentially, and compared the average uniqueness of each sample; higher means less redundant training rows.",
                 "Caution: weights fix redundancy but not leakage, so cross-validation still needs purging and an embargo, and the bootstrap here uses only the latest labels to keep it fast."]
        return result(head, [chart], None, notes)
    except Exception as e:
        return _nodata(f"weights could not be computed ({type(e).__name__})")


# ------------------------------------------------------------------ 5 ffd
def _ffd_weights(d: float, tol: float, max_terms: int = 100_000) -> np.ndarray:
    w = [1.0]
    while len(w) < max_terms:
        nxt = -w[-1] * (d - len(w) + 1) / len(w)
        if abs(nxt) < tol:
            break
        w.append(nxt)
    return np.array(w)


def _ffd(x: np.ndarray, d: float, tol: float) -> np.ndarray:
    w = _ffd_weights(d, tol)
    out = np.full(len(x), np.nan)
    L = len(w)
    if L > len(x):
        return out
    out[L - 1:] = np.convolve(x, w, mode="valid")
    return out


@engine("ffd", "Fractional differentiation", "Ch. 5", GROUP,
        "Finds the smallest differencing order that makes log price stationary while keeping memory.",
        {"tol": 1e-4})
def run_ffd(ctx, tol=1e-4):
    try:
        from statsmodels.tsa.stattools import adfuller
        p = _clean_prices(ctx)
        if p is None or len(p) < 150:
            return _nodata("need at least 150 bars")
        tol = _f(tol, 1e-4)
        if not tol > 0:
            tol = 1e-4
        x = np.log(p["close"].to_numpy(float))
        rows, ds, pvals = [], [], []
        series = {}
        for d in np.round(np.arange(0, 1.0001, 0.1), 1):
            f = _ffd(x, float(d), tol)
            ok = np.isfinite(f)
            width = int(len(_ffd_weights(float(d), tol)) - 1)
            if ok.sum() < 50:
                rows.append([float(d), width, int(ok.sum()), None, None])
                ds.append(float(d))
                pvals.append(None)
                continue
            pv = float(adfuller(f[ok], regression="c", autolag="AIC")[1])
            corr = num(np.corrcoef(f[ok], x[ok])[0, 1])
            rows.append([float(d), width, int(ok.sum()), pv, corr])
            ds.append(float(d))
            pvals.append(pv)
            series[float(d)] = f
        stat = [r[0] for r in rows if r[3] is not None and r[3] < 0.05]
        dmin = min(stat) if stat else None
        use = dmin if dmin is not None else (1.0 if 1.0 in series else None)
        head = [["Tolerance", tol], ["Minimum d with ADF p below 0.05", dmin],
                ["ADF p-value at that d", None if dmin is None else [r[3] for r in rows if r[0] == dmin][0]],
                ["Correlation with log price at that d", None if dmin is None else [r[4] for r in rows if r[0] == dmin][0]],
                ["Window width at that d", None if use is None else [r[1] for r in rows if r[0] == use][0]]]
        charts = []
        if use is not None:
            f = series[use]
            ok = np.isfinite(f)
            ttl = f"Differentiated log price, d = {use:g}" + ("" if dmin is not None else " (no d passed, showing 1.0)")
            charts.append(line(ttl, p.index[ok], {"Fractional difference": f[ok]}))
        charts.append(line("ADF p-value by d", [f"{r[0]:g}" for r in rows], {"p-value": [r[3] for r in rows]}))
        table = {"columns": ["d", "Window width", "Usable points", "ADF p-value", "Correlation with log price"], "rows": rows}
        notes = ["Applied a fixed-width fractional difference to log price for d from 0 to 1 in steps of 0.1, dropping weights below the tolerance, "
                 "and ran an augmented Dickey-Fuller test on each result; the smallest d that rejects a unit root keeps the most memory of the price level.",
                 ("No d below 1 passed the test on this sample, so the chart shows the ordinary first difference." if dmin is None else
                  f"The smallest passing d was {dmin:g}; the correlation column shows how much of the level is retained."),
                 "Caution: a stationary series is not a predictive one, the first window-width outputs are lost to warm-up, and the test is weak on a short sample, so the chosen d is a rough guide."]
        return result(head, charts, table, notes)
    except Exception as e:
        return _nodata(f"differentiation could not be computed ({type(e).__name__})")
