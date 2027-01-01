"""Feature engines: hierarchical risk parity, structural breaks, entropy, microstructure.

Own implementations of ideas from Lopez de Prado, Advances in Financial Machine Learning
(chapters 14 to 19 area). No book code is copied. Uses numpy, pandas and scipy only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage

from . import base
from .base import engine, line, result


# ------------------------------------------------------------------ helpers
def _log_returns(ctx, min_n: int):
    p = ctx.prices
    if p is None or "close" not in p or len(p) < min_n + 1:
        return None
    c = p["close"].astype(float)
    c = c[c > 0]
    if len(c) < min_n + 1:
        return None
    r = np.log(c).diff().dropna()
    return r if len(r) >= min_n else None


def _nodata(msg: str) -> dict:
    return result(notes=["not enough data: " + msg])


def _ols_t(X: np.ndarray, y: np.ndarray, k: int = 0) -> float:
    """t statistic of coefficient k from OLS via normal equations."""
    n, m = X.shape
    if n <= m:
        return np.nan
    try:
        xtx_inv = np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        return np.nan
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta
    s2 = float(resid @ resid) / (n - m)
    se = np.sqrt(max(s2 * xtx_inv[k, k], 0.0))
    return float(beta[k] / se) if se > 0 else np.nan


def _adf_t(y: np.ndarray, lags: int) -> float:
    """Dickey-Fuller t statistic on levels y, with a constant and `lags` lagged differences."""
    dy = np.diff(y)
    T = len(dy)
    if T - lags < lags + 5:
        return np.nan
    t_idx = np.arange(lags, T)
    cols = [y[t_idx]]
    for j in range(1, lags + 1):
        cols.append(dy[t_idx - j])
    cols.append(np.ones(len(t_idx)))
    X = np.column_stack(cols)
    return _ols_t(X, dy[t_idx], 0)


def _sadf_at(y: np.ndarray, end: int, min_window: int, lags: int, stride: int) -> float:
    """Supremum ADF t statistic over start points, using data up to index `end` (exclusive)."""
    best = -np.inf
    for s in range(0, end - min_window + 1, stride):
        t = _adf_t(y[s:end], lags)
        if np.isfinite(t) and t > best:
            best = t
    return best if np.isfinite(best) else np.nan


# ------------------------------------------------------------------ 16 HRP
def _quasi_diag(link: np.ndarray, n: int) -> list[int]:
    order = [int(link[-1, 0]), int(link[-1, 1])]
    while any(i >= n for i in order):
        nxt = []
        for i in order:
            if i >= n:
                row = link[i - n]
                nxt.extend([int(row[0]), int(row[1])])
            else:
                nxt.append(i)
        order = nxt
    return order


def _ivp(cov: np.ndarray) -> np.ndarray:
    w = 1.0 / np.diag(cov)
    return w / w.sum()


def _cluster_var(cov: np.ndarray, items: list[int]) -> float:
    sub = cov[np.ix_(items, items)]
    w = _ivp(sub)
    return float(w @ sub @ w)


def _bisect(cov: np.ndarray, order: list[int]) -> np.ndarray:
    w = pd.Series(1.0, index=order)
    stack = [order]
    while stack:
        cl = stack.pop()
        if len(cl) < 2:
            continue
        h = len(cl) // 2
        a, b = cl[:h], cl[h:]
        va, vb = _cluster_var(cov, a), _cluster_var(cov, b)
        alpha = 1.0 - va / (va + vb) if (va + vb) > 0 else 0.5
        w[a] *= alpha
        w[b] *= 1.0 - alpha
        stack.extend([a, b])
    return w.sort_index().to_numpy()


@engine("hrp", "Hierarchical risk parity (price plus 4 synthetic assets)", "Ch. 16", "features",
        "Tree-clustered portfolio weights compared with inverse variance and equal weight, on the close plus four synthetic companions.",
        {"max_bars": 500})
def run_hrp(ctx, max_bars: int = 500):
    r = _log_returns(ctx, 60)
    if r is None or float(r.std()) == 0:
        return _nodata("need at least 60 returns with some variation")
    r = r.iloc[-int(max_bars):]
    rng = np.random.default_rng(ctx.seed)
    sd = float(r.std())
    betas = [0.8, 0.5, 0.3, -0.2]
    noise = [0.5, 0.8, 1.0, 1.2]
    vols = [1.0, 1.5, 0.7, 2.0]
    cols = {ctx.symbol or "close": r.to_numpy()}
    for k in range(4):
        e = rng.normal(0.0, sd * noise[k], len(r))
        cols[f"synth{k + 1}"] = vols[k] * (betas[k] * r.to_numpy() + e)
    df = pd.DataFrame(cols)
    names = list(df.columns)
    n = len(names)
    cov = df.cov().to_numpy()
    corr = np.nan_to_num(df.corr().to_numpy(), nan=0.0)
    np.fill_diagonal(corr, 1.0)
    dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, None))
    iu = np.triu_indices(n, 1)
    link = linkage(dist[iu], method="single")
    order = _quasi_diag(link, n)
    w_hrp = _bisect(cov, order)
    w_ivp = _ivp(cov)
    w_eq = np.full(n, 1.0 / n)

    def pvol(w):
        return float(np.sqrt(w @ cov @ w))

    rows = [[names[i], w_hrp[i], w_ivp[i], w_eq[i]] for i in range(n)]
    notes = [
        "The close of this symbol was combined with four synthetic companions (a seeded mix of the symbol's own returns and noise, with different volatilities) because a single engine run sees one asset only; the weights for the companions are illustrative, not real assets.",
        "Assets are clustered with correlation distance sqrt(0.5 (1 - rho)) and single linkage, reordered along the tree, and weight is split down the tree in proportion to inverse cluster variance. Compare the daily volatility of the three schemes in the headline.",
        "Caution: the book stresses that covariance estimates from short samples are noisy and that HRP weights come from the same estimates, so treat them as a robustness check, not a forecast.",
    ]
    return result(
        headline=[["Quasi-diagonal order", " > ".join(names[i] for i in order)],
                  ["HRP daily volatility", pvol(w_hrp)],
                  ["Inverse-variance daily volatility", pvol(w_ivp)],
                  ["Equal-weight daily volatility", pvol(w_eq)],
                  ["Weights sum (HRP)", float(w_hrp.sum())]],
        charts=[line("Portfolio weights by scheme", names,
                     {"HRP": w_hrp, "Inverse variance": w_ivp, "Equal weight": w_eq}, kind="bar")],
        table={"columns": ["Asset", "HRP", "Inverse variance", "Equal weight"], "rows": rows},
        notes=notes,
    )


# ------------------------------------------------------------------ 17 breaks
@engine("breaks", "Structural breaks", "Ch. 17", "features",
        "Chu-Stinchcombe-White CUSUM on levels and a supremum ADF explosiveness test on log price.",
        {"min_window": 60, "lags": 1})
def run_breaks(ctx, min_window: int = 60, lags: int = 1):
    min_window = max(int(min_window), 20)
    lags = max(int(lags), 0)
    p = ctx.prices
    if p is None or "close" not in p or len(p) < min_window + 40:
        return _nodata("need at least min_window plus 40 bars")
    c = p["close"].astype(float)
    c = c[c > 0].iloc[-400:]
    if len(c) < min_window + 40:
        return _nodata("need at least min_window plus 40 positive closes")
    y = np.log(c.to_numpy())
    idx = c.index
    N = len(y)
    stride = 3

    # SADF at each end bar, trailing data only
    ends = list(range(min_window, N + 1))
    sadf = np.full(N, np.nan)
    for e in ends:
        sadf[e - 1] = _sadf_at(y, e, min_window, lags, stride)

    # Monte Carlo critical value from random walks with matched volatility, last-bar sup only
    rng = np.random.default_rng(ctx.seed)
    sd = float(np.std(np.diff(y)))
    sims = []
    for _ in range(100):
        rw = np.cumsum(rng.normal(0.0, max(sd, 1e-8), N))
        sims.append(_sadf_at(rw, N, min_window, lags, stride))
    sims = np.array([s for s in sims if np.isfinite(s)])
    if len(sims) < 20:
        return _nodata("simulation produced too few valid statistics")
    crit = float(np.quantile(sims, 0.95))
    valid = np.isfinite(sadf)
    share = float(np.mean(sadf[valid] > crit)) if valid.any() else None
    last = float(sadf[valid][-1]) if valid.any() else None

    # CSW CUSUM on levels: at each decision bar n, sup over t of |y_n - y_t| / (sigma_t sqrt(n - t))
    dy2 = np.r_[0.0, np.diff(y) ** 2]
    cs = np.cumsum(dy2)
    csw = np.full(N, np.nan)
    for n_ in range(30, N):
        t = np.arange(0, n_ - 10)
        sig2 = (cs[n_] - cs[t]) / (n_ - t)
        stat = np.abs(y[n_] - y[t]) / np.sqrt(np.maximum(sig2, 1e-18) * (n_ - t))
        crit_t = np.sqrt(4.6 + np.log(n_ - t))
        csw[n_] = float(np.max(stat / crit_t))
    csw_share = float(np.mean(csw[np.isfinite(csw)] > 1.0))

    labels = idx
    notes = [
        "Two break tests were run on log price over the last 400 bars: the supremum ADF statistic at each bar (largest Dickey-Fuller t over start points, using only data up to that bar) and the Chu-Stinchcombe-White CUSUM on levels, scaled so that a value above 1 exceeds the book's 5 percent boundary.",
        "A SADF value above the 95 percent critical value (from 100 seeded random walks of the same length and volatility, taken at the last bar and applied to every bar) points to explosive, bubble-like behaviour; the CUSUM ratio above 1 points to a level shift. Start points are sampled every third bar for speed.",
        "Caution: the critical value is simulated for one window length only and the tests are run bar by bar, so the share of flagged bars is repeated testing and overstates how often a true break occurred.",
    ]
    return result(
        headline=[["Last SADF statistic", last],
                  ["95 percent critical value (simulated)", crit],
                  ["Share of bars above critical value", share],
                  ["Share of bars with CUSUM ratio above 1", csw_share],
                  ["Bars used", N]],
        charts=[line("Supremum ADF with 95 percent critical value", labels,
                     {"SADF": sadf, "95 percent critical": np.full(N, crit)}),
                line("CUSUM ratio to 5 percent boundary", labels,
                     {"CUSUM ratio": csw, "Boundary": np.ones(N)})],
        notes=notes,
    )


# ------------------------------------------------------------------ 18 entropy
def _plugin_rate(sym: np.ndarray, word: int) -> float:
    """Plug-in entropy in bits per symbol from overlapping words of length `word`."""
    n = len(sym)
    if n < word or word < 1:
        return np.nan
    words = [tuple(sym[i:i + word]) for i in range(n - word + 1)]
    _, cnt = np.unique(np.array(words), axis=0, return_counts=True)
    p = cnt / cnt.sum()
    return float(-(p * np.log2(p)).sum() / word)


def _lz_rate(sym: np.ndarray) -> float:
    """Expanding-window match-length estimate (Kontoyiannis style) in bits per symbol."""
    s = "".join(chr(65 + int(v)) for v in sym)
    n = len(s)
    if n < 20:
        return np.nan
    acc, cnt = 0.0, 0
    for i in range(2, n):
        L = 0
        while i + L < n and s.find(s[i:i + L + 1], 0, i + L) != -1 and L < 60:
            L += 1
        acc += (L + 1) / np.log2(i)
        cnt += 1
    return float(1.0 / (acc / cnt)) if acc > 0 else np.nan


@engine("entropy", "Entropy of returns", "Ch. 18", "features",
        "Plug-in and match-length entropy of sign-coded and quantile-coded returns, with a rolling window.",
        {"word": 3, "window": 120})
def run_entropy(ctx, word: int = 3, window: int = 120):
    word = max(int(word), 1)
    window = max(int(window), 30)
    r = _log_returns(ctx, max(60, window))
    if r is None:
        return _nodata("need at least 60 returns and one full window")
    x = r.to_numpy()
    sign = (x > 0).astype(int)
    q = np.quantile(x, np.linspace(0, 1, 11)[1:-1])
    quant = np.searchsorted(q, x, side="right").astype(int)  # 0..9

    h_sign = _plugin_rate(sign, word)
    h_quant = _plugin_rate(quant, word)
    lz_sign = _lz_rate(sign)
    lz_quant = _lz_rate(quant)

    roll = np.full(len(x), np.nan)
    roll_q = np.full(len(x), np.nan)
    for i in range(window - 1, len(x)):
        roll[i] = _plugin_rate(sign[i - window + 1:i + 1], word)
        roll_q[i] = _plugin_rate(quant[i - window + 1:i + 1], 1)
    rows = [["Sign (2 symbols)", h_sign, lz_sign, 1.0],
            ["Quantile (10 symbols)", h_quant, lz_quant, float(np.log2(10))]]
    notes = [
        f"Returns were coded as up or down (2 symbols) and by decile (10 symbols, deciles fixed on the full sample); entropy is bits per symbol, from word length {word} (plug-in) and from a match-length estimate. The chart rolls a {window}-bar window using trailing data only, with word length {word} for signs and single symbols for deciles.",
        "Values near the maximum (1 bit for signs, 3.32 bits for deciles) mean the series looks random; lower values mean repeated patterns that a model could in principle use.",
        "Caution: plug-in entropy is biased low in small samples, badly so for deciles with word length above 1, and the decile cut points use the whole sample, so low readings are not evidence of predictability.",
    ]
    return result(
        headline=[["Sign entropy (bits per symbol)", h_sign],
                  ["Maximum for signs (bits)", 1.0],
                  ["Decile entropy (bits per symbol)", h_quant],
                  ["Maximum for deciles (bits)", float(np.log2(10))],
                  ["Sign match-length entropy (bits)", lz_sign]],
        charts=[line("Rolling entropy of return signs", r.index, {"Sign entropy": roll, "Maximum": np.ones(len(x))}),
                line("Rolling entropy of return deciles", r.index,
                     {"Decile entropy": roll_q, "Maximum": np.full(len(x), np.log2(10))})],
        table={"columns": ["Coding", "Plug-in", "Match-length", "Maximum"], "rows": rows},
        notes=notes,
    )


# ------------------------------------------------------------------ 19 microstructure
def _roll_spread(dp: np.ndarray) -> float:
    if len(dp) < 10:
        return np.nan
    c = float(np.cov(dp[1:], dp[:-1])[0, 1])
    return float(2.0 * np.sqrt(max(-c, 0.0)))


def _corwin_schultz(h: np.ndarray, l: np.ndarray) -> np.ndarray:
    """Spread estimate per bar from two-bar high-low ranges (relative spread)."""
    hl = np.log(h / l) ** 2
    beta = hl[1:] + hl[:-1]
    gamma = np.log(np.maximum(h[1:], h[:-1]) / np.minimum(l[1:], l[:-1])) ** 2
    k = 3.0 - 2.0 * np.sqrt(2.0)
    alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
    s = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    return np.r_[np.nan, np.clip(s, 0.0, None)]


@engine("microstructure", "Microstructure features", "Ch. 19", "features",
        "Roll spread, Parkinson volatility, Corwin-Schultz spread, Amihud illiquidity and Kyle lambda from OHLCV.",
        {"window": 60})
def run_microstructure(ctx, window: int = 60):
    window = max(int(window), 20)
    p = ctx.prices
    need = ["open", "high", "low", "close", "volume"]
    if p is None or any(c not in p for c in need) or len(p) < window + 5:
        return _nodata("need OHLCV with at least window plus 5 bars")
    d = p[need].astype(float).dropna()
    d = d[(d["high"] > 0) & (d["low"] > 0) & (d["close"] > 0) & (d["high"] >= d["low"])]
    if len(d) < window + 5:
        return _nodata("need at least window plus 5 valid bars")
    h, l, c, v = (d[k].to_numpy() for k in ("high", "low", "close", "volume"))
    dp = np.diff(c)
    ret = np.diff(np.log(c))
    dollar = (c * v)[1:]

    # tick rule: sign of price change, carry the last sign through unchanged prices
    sgn = np.sign(dp)
    last = 1.0
    for i in range(len(sgn)):
        if sgn[i] == 0:
            sgn[i] = last
        else:
            last = sgn[i]
    flow = sgn * dollar

    park_bar = np.log(h / l) ** 2 / (4.0 * np.log(2.0))
    cs = _corwin_schultz(h, l)
    amihud_bar = np.abs(ret) / np.maximum(dollar, 1e-12)

    def kyle(r_, f_):
        X = np.column_stack([f_, np.ones(len(f_))])
        try:
            return float(np.linalg.lstsq(X, r_, rcond=None)[0][0])
        except np.linalg.LinAlgError:
            return np.nan

    roll_all = _roll_spread(dp)
    park_all = float(np.sqrt(park_bar.mean()))
    cs_all = float(np.nanmean(cs))
    amihud_all = float(amihud_bar.mean())
    kyle_all = kyle(ret, flow)

    n = len(c)
    roll_rel = np.full(n, np.nan)
    cs_roll = np.full(n, np.nan)
    for i in range(window, n):
        w = slice(i - window, i + 1)
        rs = _roll_spread(dp[i - window:i])
        roll_rel[i] = rs / float(np.mean(c[w]))
        cs_roll[i] = float(np.nanmean(cs[w]))
    notes = [
        "Five estimators were computed from open, high, low, close and volume: the Roll spread from the serial covariance of close changes, Parkinson volatility from the high-low range, the Corwin-Schultz spread from two-bar ranges, Amihud illiquidity as mean absolute return per dollar traded, and Kyle lambda as the slope of return on signed dollar volume with the sign from the tick rule.",
        f"The chart shows the Roll and Corwin-Schultz spreads as a share of price over a trailing {window}-bar window; higher means costlier trading. Amihud and Kyle lambda are shown per unit of dollar volume, so compare them across time or symbols, not across scales.",
        "Caution: these are low-frequency proxies built from daily bars; the book warns they are noisy, the Roll estimate is zero whenever the covariance is positive, and the tick rule on daily closes is a weak stand-in for true trade direction.",
    ]
    return result(
        headline=[["Roll spread (price units)", roll_all],
                  ["Parkinson volatility (per bar)", park_all],
                  ["Corwin-Schultz spread (share of price)", cs_all],
                  ["Amihud illiquidity", amihud_all],
                  ["Kyle lambda (return per million dollars)", kyle_all * 1e6 if np.isfinite(kyle_all) else None]],
        charts=[line(f"Rolling {window}-bar spreads as share of price", d.index,
                     {"Roll spread": roll_rel, "Corwin-Schultz spread": cs_roll})],
        notes=notes,
    )
