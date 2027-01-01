"""Statistics engines for the Research tab: bet sizing, optimal trading rule, backtest statistics,
strategy risk and probability of backtest overfitting.

Method source: Lopez de Prado, Advances in Financial Machine Learning (chapters 10 to 15). The ideas
are implemented here in our own code and wording. Uses numpy, pandas, scipy and scikit-learn only.
"""
from __future__ import annotations

import functools
import itertools
import math

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

from . import base
from .base import engine, line, num, result

EULER = 0.5772156649015329


def _short(why: str) -> dict:
    return result(notes=[f"not enough data: {why}."])


def _guard(fn):
    """Never raise: any failure becomes a 'not enough data' result."""

    @functools.wraps(fn)
    def wrapped(ctx, **params):
        try:
            return fn(ctx, **params)
        except Exception as exc:  # noqa: BLE001 - engines must not raise on degenerate input
            return _short(f"the engine could not run on this input ({type(exc).__name__})")

    return wrapped


def _logret(ctx) -> pd.Series:
    close = pd.to_numeric(ctx.prices["close"], errors="coerce")
    close = close[close > 0].dropna()
    return np.log(close).diff().dropna()


def _thin(idx, values, n=200):
    """Reduce a series to at most n points for charting."""
    values = np.asarray(values, dtype=float)
    if len(values) <= n:
        return list(idx), values
    keep = np.unique(np.linspace(0, len(values) - 1, n).astype(int))
    return [idx[i] for i in keep], values[keep]


# ------------------------------------------------------------------ shared strategy helpers
def momentum_position(r: pd.Series, lookback: int = 20) -> pd.Series:
    """Position decided at the close of bar t from returns up to t: sign of the trailing sum."""
    return np.sign(r.rolling(lookback).sum()).fillna(0.0)


def strategy_returns(r: pd.Series, pos: pd.Series) -> pd.Series:
    """Return earned in bar t uses the position decided at the close of bar t-1 (no look-ahead)."""
    return (pos.shift(1).fillna(0.0) * r).rename("strategy")


def bets_from_positions(held: np.ndarray, rets: np.ndarray):
    """Split into bets: maximal runs of a constant non-zero position. Returns (bet returns, lengths)."""
    out_r, out_n = [], []
    i, n = 0, len(held)
    while i < n:
        if held[i] == 0:
            i += 1
            continue
        j = i
        while j + 1 < n and held[j + 1] == held[i]:
            j += 1
        out_r.append(float(np.sum(rets[i:j + 1])))
        out_n.append(j - i + 1)
        i = j + 1
    return np.array(out_r), np.array(out_n)


def sharpe(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    sd = x.std(ddof=1) if len(x) > 1 else 0.0
    return float(x.mean() / sd) if sd > 0 else 0.0


def psr(sr: float, bench: float, n: int, skew: float, kurt: float) -> float:
    """Probabilistic Sharpe ratio: P(true SR > bench), skew and kurtosis aware (kurt is raw, normal = 3)."""
    den = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    if n < 3 or not den > 0:
        return float("nan")
    return float(stats.norm.cdf((sr - bench) * math.sqrt(n - 1) / math.sqrt(den)))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """Expected maximum Sharpe among n_trials independent trials with zero true skill."""
    if n_trials <= 1 or not var_sr > 0:
        return 0.0
    z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    return float(math.sqrt(var_sr) * ((1.0 - EULER) * z1 + EULER * z2))


def hhi_concentration(x: np.ndarray) -> float:
    """Normalised Herfindahl index of the shares of x (0 evenly spread, 1 all in one). NaN under 3 items."""
    x = np.asarray(x, dtype=float)
    if len(x) < 3 or x.sum() <= 0:
        return float("nan")
    w = x / x.sum()
    return float((np.sum(w * w) - 1.0 / len(x)) / (1.0 - 1.0 / len(x)))


def drawdown_stats(log_ret: np.ndarray):
    eq = np.exp(np.cumsum(log_ret))
    peak = np.maximum.accumulate(np.r_[1.0, eq])[1:]
    dd = eq / peak - 1.0
    under = dd < 0
    longest = run = 0
    for u in under:
        run = run + 1 if u else 0
        longest = max(longest, run)
    return eq, dd, longest, float(under.mean())


# ------------------------------------------------------------------ 11 bet sizing
def size_from_probability(p: np.ndarray) -> np.ndarray:
    """Bet size 2*Phi(z) - 1 with z = (p - 1/2) / sqrt(p (1 - p)), for the probability of a positive move."""
    p = np.clip(np.asarray(p, dtype=float), 0.01, 0.99)
    z = (p - 0.5) / np.sqrt(p * (1.0 - p))
    return 2.0 * stats.norm.cdf(z) - 1.0


def discretise(size: np.ndarray, step: float) -> np.ndarray:
    if step <= 0:
        return np.asarray(size, dtype=float)
    return np.clip(np.round(np.asarray(size, dtype=float) / step) * step, -1.0, 1.0)


@engine("sizing", "Bet sizing from probabilities", "Chapter 10", "statistics",
        "Turns a predicted probability of a rise into a bet size, averages active bets and rounds to a step.",
        {"step": 0.1})
@_guard
def run_sizing(ctx, step=0.1, **_):
    from sklearn.linear_model import LogisticRegression

    step = float(step)
    r = _logret(ctx)
    if len(r) < 120:
        return _short("need at least 120 daily returns for the sizing model")
    X = pd.concat({f"lag{k}": r.shift(k) for k in (1, 2, 3)}, axis=1)
    y = (r > 0).astype(int)
    data = pd.concat([X, y.rename("y")], axis=1).dropna()
    cut = len(data) // 2
    train, test = data.iloc[:cut], data.iloc[cut:]
    if train["y"].nunique() < 2:
        return _short("the training half has only one outcome class")
    scale = train.iloc[:, :3].std().replace(0, 1.0)
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
    model.fit(train.iloc[:, :3] / scale, train["y"])
    p = model.predict_proba(test.iloc[:, :3] / scale)[:, 1]
    raw = pd.Series(size_from_probability(p), index=test.index)
    horizon = 5
    avg = raw.rolling(horizon, min_periods=1).mean()
    disc = pd.Series(discretise(avg.to_numpy(), step), index=test.index)
    turn_before = float(avg.diff().abs().mean())
    turn_after = float(disc.diff().abs().mean())
    labels, a = _thin(list(test.index), avg.to_numpy())
    _, d = _thin(list(test.index), disc.to_numpy())
    chart = line("Bet size over time (test half)", labels, {"Average size": a, "Rounded size": d})
    notes = [
        "A logistic model on the last three returns, fitted on the first half of the history, gives the probability of a "
        "rise in the second half; each probability becomes a size between -1 and 1.",
        f"Sizes are averaged over the last {horizon} bars (active bets) and then rounded to steps of {step}; rounding "
        "lowers turnover, so compare the two turnover numbers.",
        "Caution: a probability near one half gives a size near zero, and on a near random series the model has no edge, "
        "so do not read the sizes as a trading signal.",
    ]
    return result(
        headline=[["Average absolute size", float(avg.abs().mean())],
                  ["Turnover before rounding", turn_before],
                  ["Turnover after rounding", turn_after],
                  ["Step", step],
                  ["Test bars", int(len(test))]],
        charts=[chart], notes=notes)


# ------------------------------------------------------------------ 12 optimal trading rule
def estimate_ou(log_close: np.ndarray):
    """OLS of P_t on P_{t-1}: returns (phi, equilibrium E, residual sigma)."""
    y, x = log_close[1:], log_close[:-1]
    A = np.c_[np.ones(len(x)), x]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    phi = float(coef[1])
    E = float(coef[0] / (1.0 - phi)) if abs(1.0 - phi) > 1e-9 else float(np.mean(log_close))
    return phi, E, float(resid.std(ddof=2))


def otr_grid(phi: float, sigma: float, n_paths: int, mesh: int, seed: int, max_hold: int = 100):
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal((n_paths, max_hold))
    x = np.zeros((n_paths, max_hold + 1))  # deviation from equilibrium; trade opens at deviation zero
    for t in range(1, max_hold + 1):
        x[:, t] = phi * x[:, t - 1] + sigma * eps[:, t - 1]
    pnl = x[:, 1:] - x[:, [0]]
    levels = np.linspace(0.5, 10.0, mesh)
    rows = []
    for pt in levels:
        hit_pt = pnl >= pt * sigma
        for sl in levels:
            hit_sl = pnl <= -sl * sigma
            hit = hit_pt | hit_sl
            any_hit = hit.any(axis=1)
            first = np.where(any_hit, hit.argmax(axis=1), max_hold - 1)
            exit_pnl = pnl[np.arange(n_paths), first]
            sd = exit_pnl.std(ddof=1)
            sr = float(exit_pnl.mean() / sd) if sd > 0 else float("nan")
            rows.append((float(pt), float(sl), sr, float(exit_pnl.mean()), float(sd)))
    return rows


@engine("otr", "Optimal trading rule", "Chapter 13", "statistics",
        "Simulates mean-reverting paths and scores a mesh of profit-take and stop-loss pairs by Sharpe.",
        {"phi_from_halflife": 10, "sigma": 1, "n_paths": 2000, "mesh": 10})
@_guard
def run_otr(ctx, phi_from_halflife=10, sigma=1, n_paths=2000, mesh=10, **_):
    close = pd.to_numeric(ctx.prices["close"], errors="coerce")
    close = close[close > 0].dropna()
    if len(close) < 100:
        return _short("need at least 100 closing prices to estimate the mean-reversion speed")
    n_paths, mesh = int(max(50, min(n_paths, 5000))), int(max(2, min(mesh, 20)))
    phi_hat, E, sig_hat = estimate_ou(np.log(close.to_numpy()))
    phi_half = 2.0 ** (-1.0 / float(phi_from_halflife)) if phi_from_halflife > 0 else 0.9
    used_hist = 0.0 < phi_hat < 0.999
    phi = phi_hat if used_hist else phi_half
    sig = float(sigma) if float(sigma) > 0 else 1.0
    rows = otr_grid(phi, sig, n_paths, mesh, int(ctx.seed))
    ok = [r for r in rows if math.isfinite(r[2])]
    if not ok:
        return _short("no mesh node produced a defined Sharpe ratio")
    ok.sort(key=lambda r: -r[2])
    top = ok[:10]
    best = top[0]
    allsr = np.array([r[2] for r in ok])
    chart = line("Sharpe of the ten best profit-take and stop pairs",
                 [f"PT {r[0]:.1f} / SL {r[1]:.1f}" for r in top], {"Sharpe": [r[2] for r in top]}, kind="bar")
    notes = [
        f"The mean-reversion speed was estimated from the closing prices by least squares (phi {phi_hat:.3f}); "
        + ("that estimate was used." if used_hist else
           f"it is too close to a random walk, so phi {phi:.3f} from the half-life of {phi_from_halflife} bars was used instead."),
        "Paths were simulated and every profit-take and stop pair on the mesh (in units of sigma, maximum holding 100 bars) "
        "was scored by the mean over the standard deviation of exit profit; the table lists the ten best nodes.",
        "Caution: near a random walk the surface is flat and the best node is noise, so do not tune the rule on history. "
        "The printed book code used a 21-point mesh starting at zero; this mesh starts at 0.5 sigma.",
    ]
    return result(
        headline=[["Best profit-take (sigma)", best[0]], ["Best stop-loss (sigma)", best[1]],
                  ["Best Sharpe", best[2]], ["Estimated phi", phi_hat], ["Phi used", phi],
                  ["Spread of Sharpe across nodes", float(allsr.max() - allsr.min())]],
        charts=[chart],
        table={"columns": ["Profit-take", "Stop-loss", "Sharpe", "Mean profit", "Std of profit"],
               "rows": [list(r) for r in top]},
        notes=notes)


# ------------------------------------------------------------------ 13 backtest statistics
@engine("backtest_stats", "Backtest statistics", "Chapter 14", "statistics",
        "Sharpe, probabilistic and deflated Sharpe, drawdown, concentration and turnover for a momentum rule.",
        {"n_trials": 1, "lookback": 20})
@_guard
def run_backtest_stats(ctx, n_trials=1, lookback=20, **_):
    r = _logret(ctx)
    lookback = int(max(2, lookback))
    if len(r) < lookback + 60:
        return _short("need at least the lookback plus 60 daily returns")
    pos = momentum_position(r, lookback)
    sr_ret = strategy_returns(r, pos).iloc[lookback:]
    x = sr_ret.to_numpy()
    n = len(x)
    sr = sharpe(x)
    ann = sr * math.sqrt(252)
    skew = float(stats.skew(x)) if n > 2 else 0.0
    kurt = float(stats.kurtosis(x, fisher=False)) if n > 3 else 3.0
    p0 = psr(sr, 0.0, n, skew, kurt)
    trials = int(n_trials) if n_trials and int(n_trials) > 0 else 1
    var_sr = (1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr) / max(n - 1, 1)
    sr0 = expected_max_sharpe(trials, var_sr)
    dsr = psr(sr, sr0, n, skew, kurt)
    eq, dd, longest, frac_under = drawdown_stats(x)
    held = pos.shift(1).fillna(0.0).iloc[lookback:].to_numpy()
    bet_r, bet_n = bets_from_positions(held, x)
    hhi_pos = hhi_concentration(bet_r[bet_r > 0])
    hhi_neg = hhi_concentration(-bet_r[bet_r < 0])
    turnover = float(np.mean(np.abs(np.diff(np.r_[0.0, held]))))
    idx = list(sr_ret.index)
    labels, e = _thin(idx, eq)
    _, d = _thin(idx, dd)
    chart = line("Equity and drawdown", labels, {"Equity": e, "Drawdown": d})
    notes = [
        f"A fixed momentum rule (sign of the last {lookback} returns, held from the next bar) was run on the closes; "
        "Sharpe is annualised with 252 bars, and the probabilistic Sharpe is the chance the true Sharpe is above zero "
        "after allowing for skew and kurtosis.",
        "Concentration is the normalised Herfindahl index of bet profits (near 0 spread evenly, near 1 dominated by one bet), "
        "and time under water is the share of bars below the previous equity peak.",
        f"Caution: the deflated Sharpe only corrects for the {trials} trial(s) you declare; if other variants were tried "
        "off the record, set n_trials higher, because one rule on one history is not evidence of skill.",
    ]
    return result(
        headline=[["Annualised Sharpe", ann], ["Probabilistic Sharpe vs zero", p0],
                  ["Deflated Sharpe", dsr], ["Trials assumed", trials],
                  ["Max drawdown", float(dd.min())], ["Longest time under water (bars)", longest],
                  ["Share of bars under water", frac_under],
                  ["Concentration of winning bets", hhi_pos], ["Concentration of losing bets", hhi_neg],
                  ["Number of bets", int(len(bet_r))],
                  ["Average holding (bars)", float(bet_n.mean()) if len(bet_n) else None],
                  ["Turnover per bar", turnover], ["Skew", skew], ["Kurtosis", kurt]],
        charts=[chart], notes=notes)


# ------------------------------------------------------------------ 14 strategy risk
def sharpe_of_precision(p: float, win: float, loss: float, freq: float) -> float:
    """Annualised Sharpe of a bet that wins `win` with probability p and loses `loss` otherwise."""
    mean = p * win - (1 - p) * loss
    sd = (win + loss) * math.sqrt(p * (1 - p))
    return math.sqrt(freq) * mean / sd if sd > 0 else float("inf") if mean > 0 else float("-inf")


def implied_precision(win: float, loss: float, target: float, freq: float) -> float:
    """Smallest precision p whose annualised Sharpe reaches `target` for the given payoffs."""
    lo = loss / (win + loss) + 1e-9  # mean is zero here, Sharpe is zero
    hi = 1.0 - 1e-12
    if sharpe_of_precision(hi, win, loss, freq) < target:
        return float("nan")
    return float(brentq(lambda p: sharpe_of_precision(p, win, loss, freq) - target, lo, hi))


@engine("strategy_risk", "Strategy risk", "Chapter 15", "statistics",
        "Precision and payoff of realised bets, the precision needed for a target Sharpe, and the chance of failure.",
        {"target_sharpe": 1.0, "bets_per_year": 52})
@_guard
def run_strategy_risk(ctx, target_sharpe=1.0, bets_per_year=52, **_):
    r = _logret(ctx)
    if len(r) < 120:
        return _short("need at least 120 daily returns")
    lookback = 20
    pos = momentum_position(r, lookback)
    x = strategy_returns(r, pos).iloc[lookback:]
    held = pos.shift(1).fillna(0.0).iloc[lookback:].to_numpy()
    bets, _ = bets_from_positions(held, x.to_numpy())
    if len(bets) < 10:
        return _short("fewer than 10 realised bets")
    wins, losses = bets[bets > 0], -bets[bets < 0]
    if len(wins) == 0 or len(losses) == 0:
        return _short("the bets are all winners or all losers, so payoffs cannot be estimated")
    p_hat = len(wins) / len(bets)
    a, b = float(wins.mean()), float(losses.mean())
    freq = float(bets_per_year)
    need = implied_precision(a, b, float(target_sharpe), freq)
    if not math.isfinite(need):
        return _short("the target Sharpe cannot be reached with these payoffs")
    rng = np.random.default_rng(int(ctx.seed))
    draws = rng.integers(0, len(bets), (5000, len(bets)))
    p_boot = (bets[draws] > 0).mean(axis=1)
    p_fail = float((p_boot < need).mean())
    chart = line("Bootstrapped precision", ["10th percentile", "Median", "90th percentile", "Needed"],
                 {"Precision": [float(np.percentile(p_boot, 10)), float(np.median(p_boot)),
                                float(np.percentile(p_boot, 90)), need]}, kind="bar")
    verdict = "discard" if p_fail > 0.05 else "keep for further study"
    notes = [
        "Realised bets of a momentum rule (runs of one position) give the precision and the payoff ratio; the precision "
        f"needed for an annualised Sharpe of {target_sharpe} at {bets_per_year} bets a year is solved from those payoffs.",
        f"The probability of failure is the share of bootstrapped precisions below that need; above 5 percent (a book "
        f"practice threshold) the strategy is discarded, so this one is: {verdict}.",
        "Caution: the bootstrap treats bets as independent and the payoffs as fixed, and with few bets the precision estimate "
        "is wide, so a pass here is not proof of skill.",
    ]
    return result(
        headline=[["Realised precision", p_hat], ["Average win", a], ["Average loss", b], ["Payoff ratio", a / b],
                  ["Precision needed", need], ["Probability of failure", p_fail], ["Verdict", verdict],
                  ["Bets", int(len(bets))]],
        charts=[chart], notes=notes)


# ------------------------------------------------------------------ 15 probability of backtest overfitting
def variant_returns(r: pd.Series, fasts, slows) -> pd.DataFrame:
    cols = {}
    for f in fasts:
        for s in slows:
            if f >= s:
                continue
            price = r.cumsum()
            sig = np.sign(price.rolling(f).mean() - price.rolling(s).mean()).fillna(0.0)
            cols[f"{f}/{s}"] = strategy_returns(r, sig)
    return pd.DataFrame(cols)


def cscv(M: np.ndarray, S: int = 8):
    """Combinatorially symmetric cross-validation. M is time x variants. Returns logits, IS and OOS Sharpe of the pick."""
    T, N = M.shape
    L = T // S
    blocks = [M[i * L:(i + 1) * L] for i in range(S)]

    def sr(a):
        sd = a.std(axis=0, ddof=1)
        return np.where(sd > 0, a.mean(axis=0) / np.where(sd > 0, sd, 1.0), 0.0)

    logits, is_best, oos_best = [], [], []
    for comb in itertools.combinations(range(S), S // 2):
        rest = [i for i in range(S) if i not in comb]
        is_sr = sr(np.vstack([blocks[i] for i in comb]))
        oos_sr = sr(np.vstack([blocks[i] for i in rest]))
        star = int(np.argmax(is_sr))
        rank = int((oos_sr < oos_sr[star]).sum()) + 1 + 0.5 * int((oos_sr == oos_sr[star]).sum() - 1)
        w = rank / (N + 1.0)
        logits.append(math.log(w / (1.0 - w)))
        is_best.append(float(is_sr[star]))
        oos_best.append(float(oos_sr[star]))
    return np.array(logits), np.array(is_best), np.array(oos_best)


@engine("pbo", "Probability of backtest overfitting", "Chapter 14", "statistics",
        "Combinatorially symmetric cross-validation over about 40 moving-average crossover variants.",
        {"blocks": 8})
@_guard
def run_pbo(ctx, blocks=8, **_):
    S = int(blocks)
    if S < 4 or S % 2:
        S = 8
    r = _logret(ctx)
    fasts, slows = (5, 8, 10, 15, 20, 25, 30, 40), (50, 60, 80, 100, 120)
    if len(r) < 300:
        return _short("need at least 300 daily returns for 40 crossover variants")
    M = variant_returns(r, fasts, slows).iloc[max(slows):]
    T = (len(M) // S) * S
    if T < S * 10 or M.shape[1] < 4:
        return _short("too few bars per block after the warm-up")
    M = M.iloc[len(M) - T:]
    logits, is_b, oos_b = cscv(M.to_numpy(), S)
    pbo = float((logits <= 0).mean())
    slope = float(np.polyfit(is_b, oos_b, 1)[0]) if np.std(is_b) > 0 else float("nan")
    edges = np.linspace(min(logits.min(), -0.01), max(logits.max(), 0.01), 11)
    counts, _ = np.histogram(logits, bins=edges)
    chart = line("Rank logits of the in-sample best variant", [f"{(edges[i] + edges[i + 1]) / 2:.2f}" for i in range(10)],
                 {"Combinations": counts.tolist()}, kind="bar")
    notes = [
        f"{M.shape[1]} moving-average crossover variants were scored on every split of {S} time blocks into equal "
        "training and test halves; the best training variant is ranked among all variants on the test half and the rank "
        "is turned into a logit.",
        "PBO is the share of splits where the training winner lands at or below the median on the test half (logit at or "
        "below zero); degradation is the average training Sharpe minus the test Sharpe of that winner.",
        "Caution: the splits reuse the same history, so they are not independent, and a low PBO says the selection "
        "was stable here, not that the variants have an edge.",
    ]
    return result(
        headline=[["Probability of backtest overfitting", pbo],
                  ["Mean training Sharpe of winner", float(is_b.mean())],
                  ["Mean test Sharpe of winner", float(oos_b.mean())],
                  ["Performance degradation", float(is_b.mean() - oos_b.mean())],
                  ["Slope of test on training Sharpe", slope],
                  ["Median logit", float(np.median(logits))],
                  ["Variants", int(M.shape[1])], ["Splits", int(len(logits))]],
        charts=[chart], notes=notes)
