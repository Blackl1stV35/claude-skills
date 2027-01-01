"""Computation engines for the Research tab: multiprocessing (chapter 20) and brute-force
integer portfolio search (chapter 21). Own implementation of the ideas in Lopez de Prado,
Advances in Financial Machine Learning; no book code is reproduced.
"""
from __future__ import annotations

import itertools
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import base
from .base import engine, line, num, result

_MIN_WIN = 15      # shortest regression window inside the statistic
_T_MIN = 30        # first atom ends at this bar


def _log_returns(ctx) -> np.ndarray:
    try:
        close = pd.to_numeric(ctx.prices["close"], errors="coerce").astype(float)
    except Exception:
        return np.array([])
    close = close[close > 0].dropna()
    r = np.diff(np.log(close.to_numpy()))
    return r[np.isfinite(r)]


def _nodata(msg: str) -> dict:
    return result(notes=["not enough data: " + msg])


# ----------------------------------------------------------------- chapter 20
def linear_partition(n_atoms: int, n_jobs: int) -> list[int]:
    """Boundaries of n_jobs chunks of near-equal atom count. Returns the sizes."""
    n_jobs = max(1, min(int(n_jobs), int(n_atoms)))
    edges = np.rint(np.linspace(0, n_atoms, n_jobs + 1)).astype(int)
    return [int(s) for s in np.diff(edges) if s > 0]


def nested_partition(n_atoms: int, n_jobs: int) -> list[int]:
    """Chunk sizes for atoms whose cost grows linearly with the atom index (a triangle of
    work), so that every chunk holds about the same total work. Each boundary b solves
    b^2 + b = prev^2 + prev + N(N+1)/J. The recurrence runs on unrounded values and the
    boundaries are rounded once at the end."""
    n_jobs = max(1, min(int(n_jobs), int(n_atoms)))
    step = n_atoms * (n_atoms + 1.0) / n_jobs
    b = [0.0]
    for _ in range(n_jobs):
        prev = b[-1]
        b.append((-1.0 + math.sqrt(1.0 + 4.0 * (prev * prev + prev + step))) / 2.0)
    edges = np.rint(np.array(b)).astype(int)
    edges[-1] = n_atoms
    edges = np.maximum.accumulate(edges)
    return [int(s) for s in np.diff(edges) if s > 0]


def _sadf_chunk(args):
    """Worker (module level so spawn can import it). Atom i is the sup over window starts of
    the Dickey-Fuller t statistic for the window ending at bar T_MIN + i."""
    y, lo, hi = args
    y = np.asarray(y, dtype=float)
    x = y[:-1]
    d = np.diff(y)
    z = np.zeros(1)
    px, pd_ = np.concatenate([z, np.cumsum(x)]), np.concatenate([z, np.cumsum(d)])
    pxx, pxd = np.concatenate([z, np.cumsum(x * x)]), np.concatenate([z, np.cumsum(x * d)])
    pdd = np.concatenate([z, np.cumsum(d * d)])
    out = np.zeros(hi - lo)
    with np.errstate(all="ignore"):
        for k, i in enumerate(range(lo, hi)):
            t = _T_MIN + i
            s = np.arange(0, t - _MIN_WIN + 1)
            n = (t - s).astype(float)
            sx, sd = px[t] - px[s], pd_[t] - pd_[s]
            sxx, sxd, sdd = pxx[t] - pxx[s], pxd[t] - pxd[s], pdd[t] - pdd[s]
            den = n * sxx - sx * sx
            b = (n * sxd - sx * sd) / den
            a = (sd - b * sx) / n
            sse = np.maximum(sdd - a * sd - b * sxd, 0.0)
            se2 = sse / (n - 2.0) / (sxx - sx * sx / n)
            tstat = b / np.sqrt(se2)
            tstat = tstat[np.isfinite(tstat)]
            out[k] = float(tstat.max()) if tstat.size else 0.0
    return out


def _warm(_):
    return 1


def _run_chunks(pool, y, sizes):
    edges = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    jobs = [(y, int(edges[k]), int(edges[k + 1])) for k in range(len(sizes))]
    return np.concatenate(list(pool.map(_sadf_chunk, jobs))) if pool else np.concatenate([_sadf_chunk(j) for j in jobs])


@engine("parallel", "Parallel jobs", "Chapter 20", "compute",
        "Splits a rolling explosiveness statistic across worker processes and compares with a serial run.",
        {"workers": 2, "n_atoms": 2000})
def run_parallel(ctx, workers=2, n_atoms=2000, **_):
    r = _log_returns(ctx)
    if len(r) < _T_MIN + _MIN_WIN + 10:
        return _nodata("need at least %d returns" % (_T_MIN + _MIN_WIN + 10))
    y = np.cumsum(r)
    workers = max(1, int(workers))
    n_atoms = int(max(10, min(int(n_atoms), len(y) - 1 - _T_MIN)))
    n_jobs = max(workers * 2, 2)
    nested = nested_partition(n_atoms, n_jobs)
    linear = linear_partition(n_atoms, n_jobs)

    t0 = time.perf_counter()
    serial = _run_chunks(None, y, nested)
    t_serial = time.perf_counter() - t0

    notes_extra = []
    par, t_par, t_start = serial, float("nan"), float("nan")
    try:
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_warm, range(workers * 2)))
            t_start = time.perf_counter() - t0
            t1 = time.perf_counter()
            par = _run_chunks(pool, y, nested)
            t_par = time.perf_counter() - t1
    except Exception as exc:  # pools can fail in restricted hosts
        notes_extra.append("The worker pool could not start (%s), so only the serial run is shown."
                           % type(exc).__name__)
    identical = bool(np.array_equal(serial, par))
    speed = t_serial / t_par if t_par and t_par > 0 else float("nan")

    # work balance: cost of an atom grows with its index
    def imbalance(sizes):
        e = np.concatenate([[0], np.cumsum(sizes)])
        w = np.array([(e[k + 1] * (e[k + 1] + 1) - e[k] * (e[k] + 1)) / 2.0 for k in range(len(sizes))])
        return float(w.max() / w.mean())

    stat_idx = ctx.prices.index[1:][_T_MIN:_T_MIN + n_atoms] if len(ctx.prices) == len(r) + 1 else range(n_atoms)
    step = max(1, n_atoms // 200)
    notes = [
        "Each atom is the largest Dickey-Fuller t statistic over all window starts ending at one bar, so its cost grows "
        "with the bar index; atoms were grouped into %d jobs with the nested (triangular) partition and run on %d workers and serially."
        % (len(nested), workers),
        "Read the speed-up with care: it is timed after the pool has started, and short jobs can be slower in parallel because "
        "of process start-up and data transfer; the outputs must match exactly.",
        "Caution: the book warns that parallel code must be checked against a serial run, and a statistic that uses a full "
        "window ending at each bar is only usable at that bar, never earlier.",
    ] + notes_extra
    return result(
        headline=[["Speed-up (workers vs serial)", num(speed)], ["Outputs identical", identical],
                  ["Serial seconds", num(t_serial)], ["Parallel seconds", num(t_par)],
                  ["Pool start-up seconds", num(t_start)], ["Atoms", n_atoms], ["Workers", workers],
                  ["Work imbalance, nested (max/mean)", num(imbalance(nested))],
                  ["Work imbalance, linear (max/mean)", num(imbalance(linear))]],
        charts=[
            line("Atoms per job, linear versus nested partition", range(1, len(nested) + 1),
                 {"Nested partition": nested, "Linear partition": (linear + [0] * len(nested))[:len(nested)]}, "bar"),
            line("Explosiveness statistic by end bar", [str(x)[:10] for x in list(stat_idx)[::step]],
                 {"Largest Dickey-Fuller t": [num(v) for v in serial[::step]]}),
        ],
        table={"columns": ["job", "nested atoms", "linear atoms"],
               "rows": [[k + 1, nested[k], linear[k] if k < len(linear) else None] for k in range(len(nested))]},
        notes=notes,
    )


# ----------------------------------------------------------------- chapter 21
def weight_grid(n_assets: int, grid: int) -> np.ndarray:
    """All distinct integer weight vectors (k_1..k_n) with k_i >= 0 and sum = grid, divided by grid."""
    rows = []

    def rec(prefix, left, slots):
        if slots == 1:
            rows.append(prefix + [left])
            return
        for k in range(left + 1):
            rec(prefix + [k], left - k, slots - 1)

    rec([], grid, n_assets)
    return np.array(rows, dtype=float) / grid


@engine("brute", "Brute-force portfolio path (price plus 2 synthetic assets)", "Chapter 21", "compute",
        "Searches every integer-weight trajectory over a few horizons and compares it with choosing each horizon alone.",
        {"n_assets": 3, "grid": 4, "horizons": 3})
def run_brute(ctx, n_assets=3, grid=4, horizons=3, **_):
    n_assets, grid, horizons = int(n_assets), int(grid), int(horizons)
    if n_assets < 2 or grid < 1 or horizons < 1:
        return _nodata("n_assets must be at least 2, grid and horizons at least 1")
    r = _log_returns(ctx)
    if len(r) < horizons * 20:
        return _nodata("need at least %d returns for %d horizons" % (horizons * 20, horizons))
    W = weight_grid(n_assets, grid)
    K = len(W)
    if K ** horizons > 2_000_000:
        return _nodata("%d trajectories is too many for a brute-force run; lower grid, assets or horizons" % (K ** horizons))

    rng = np.random.default_rng(ctx.seed + 7919)
    mu0, sd0 = float(np.mean(r)), float(np.std(r))
    if not sd0 > 0:
        return _nodata("returns have no variation")
    zr = (r - mu0) / sd0
    cols = [r]
    for k in range(n_assets - 1):
        rho = 0.3 + 0.2 * k
        e = rng.standard_normal(len(r))
        cols.append(mu0 * (0.5 + k) + sd0 * (0.8 + 0.3 * k) * (rho * zr + math.sqrt(1 - rho * rho) * e))
    R = np.column_stack(cols)
    names = [ctx.symbol or "Asset"] + ["Synthetic %d" % (k + 1) for k in range(n_assets - 1)]

    blocks = np.array_split(np.arange(len(r)), horizons)
    L = np.array([len(b) for b in blocks], dtype=float)
    mu = [R[b].mean(axis=0) for b in blocks]
    cov = [np.atleast_2d(np.cov(R[b], rowvar=False)) for b in blocks]
    gross = [L[h] * (W @ mu[h]) for h in range(horizons)]
    var = [np.maximum(L[h] * np.einsum("ki,ij,kj->k", W, cov[h], W), 1e-18) for h in range(horizons)]
    c_scale = 0.002
    cost = c_scale * np.sqrt(np.abs(W[:, None, :] - W[None, :, :])).sum(axis=2)   # K x K
    cost0 = c_scale * np.sqrt(np.abs(W)).sum(axis=1)                               # from cash

    # every trajectory: running net return, variance and last choice
    m = gross[0] - cost0
    v = var[0].copy()
    last = np.arange(K)
    paths = last[:, None]
    for h in range(1, horizons):
        m = (m[:, None] + gross[h][None, :] - cost[last, :]).ravel()
        v = (v[:, None] + var[h][None, :]).ravel()
        paths = np.column_stack([np.repeat(paths, K, axis=0), np.tile(np.arange(K), len(last))])
        last = paths[:, -1]
    T = float(L.sum())
    sharpe_all = m / np.sqrt(v) / math.sqrt(T) * math.sqrt(252.0)
    best = int(np.argmax(sharpe_all))
    best_path = paths[best]

    # static choice: each horizon on its own net Sharpe, given the previous pick
    prev_w, static_path, prev_idx = np.zeros(n_assets), [], None
    for h in range(horizons):
        step_cost = cost0 if prev_idx is None else cost[prev_idx]
        k = int(np.argmax((gross[h] - step_cost) / np.sqrt(var[h])))
        static_path.append(k)
        prev_idx = k
    static_path = np.array(static_path)
    # locate static path among all trajectories (distinct rows, so the match is unique)
    flat = 0
    for k in static_path:
        flat = flat * K + int(k)
    sharpe_static = float(sharpe_all[flat])

    n_distinct_w = len({tuple(row) for row in W.tolist()})
    notes = [
        "Weights are non-negative multiples of 1/%d that sum to one (%d distinct vectors); every one of the %d distinct trajectories over %d horizons was scored "
        "by net Sharpe (annualised), with costs growing with the square root of each absolute weight change." % (grid, n_distinct_w, len(paths), horizons),
        "The first asset is the real close series; the other %d are seeded synthetic companions with different means, volatilities and correlations, so treat the weights as a demonstration, not advice." % (n_assets - 1),
        "Caution: the best trajectory is chosen on the same data it is scored on, so the Sharpe is an in-sample maximum and the book warns that such searches overfit; the cost scale of %.3f is an assumption." % c_scale,
    ]
    wl = lambda path: [[round(float(x), 4) for x in W[k]] for k in path]
    gw, sw = wl(best_path), wl(static_path)
    series = {}
    for a in range(n_assets):
        series["Best path: " + names[a]] = [gw[h][a] for h in range(horizons)]
        series["Static: " + names[a]] = [sw[h][a] for h in range(horizons)]
    return result(
        headline=[["Net Sharpe, best trajectory", num(sharpe_all[best])], ["Net Sharpe, static horizon-by-horizon", num(sharpe_static)],
                  ["Trajectories evaluated", int(len(paths))], ["Distinct weight vectors", n_distinct_w],
                  ["Gain from searching the whole path", num(sharpe_all[best] - sharpe_static)]],
        charts=[line("Net Sharpe: best trajectory versus static choice", ["Best trajectory", "Static choice"],
                     {"Net Sharpe": [num(sharpe_all[best]), num(sharpe_static)]}, "bar"),
                line("Chosen weights by horizon", ["Horizon %d" % (h + 1) for h in range(horizons)], series)],
        table={"columns": ["horizon", "best path weights", "static weights"],
               "rows": [[h + 1, " / ".join("%.2f" % x for x in gw[h]), " / ".join("%.2f" % x for x in sw[h])] for h in range(horizons)]},
        notes=notes,
    )
