"""Confidence intervals: bootstrap over test questions, stratified by topic.

Every metric in the kill-set reports is a function of per-question results (recall@k, or answer correctness),
healthy and in each failure set. Resampling the QUESTIONS (within each topic, so every topic keeps its size)
and recomputing the metric gives its sampling uncertainty: would the result hold for another draw of test
questions from the same topics? Failure sets are not resampled: the scenarios enumerate every set, so they
are the population, not a sample (with --sample-sets the interval ignores that extra uncertainty).
All layouts share the same resamples, so differences between layouts get PAIRED intervals, which are much
tighter than two separate intervals: both layouts answer the same questions.

Intervals are normal bootstrap intervals: estimate +- z * (standard deviation of the replicates). For means
(recall, loss, accuracy) this equals the percentile interval to 3 decimals. The topic metrics are low order
statistics of ~50 noisy topic means (the worst topic is a minimum; some topics have only a few test
questions): resampling adds noise, so nearly all replicates fall below the estimate, and percentile or
bias-corrected (BC) intervals then exclude the estimate or collapse to a point. The normal interval keeps the
bootstrap's measure of spread without that artefact. The worst-topic estimate itself is biased low (a minimum
of noisy means); the paired differences between layouts are the robust comparison.
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

N_BOOT = 1000
LEVEL = 0.95
GAP_KEYS = ("topic_p10", "topic_worst")


def resample_counts(strata, n_boot: int = N_BOOT, seed: int = 0) -> np.ndarray:
    """(n_boot, n) how often each question is drawn in each resample; every stratum keeps its size."""
    strata = np.asarray(strata)
    rng = np.random.default_rng(seed)
    C = np.zeros((n_boot, len(strata)))
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        draws = idx[rng.integers(0, len(idx), size=(n_boot, len(idx)))]
        np.add.at(C, (np.repeat(np.arange(n_boot), len(idx)), draws.ravel()), 1)
    return C


def interval(est: float, reps, level: float = LEVEL) -> tuple[float, float, float]:
    """(estimate, low, high): normal bootstrap interval, estimate +- z * standard deviation of the replicates."""
    reps = np.asarray(reps, dtype=float)
    reps = reps[np.isfinite(reps)]
    if len(reps) < 2 or not np.isfinite(est):
        return (est, float("nan"), float("nan"))
    half = NormalDist().inv_cdf(0.5 + level / 2) * float(reps.std(ddof=1))
    return (est, est - half, est + half)


def topic_matrix(topics, background) -> np.ndarray:
    """(n, K) one-hot topic membership of each question; background topics get no column."""
    names = sorted(set(topics) - set(background))
    pos = {t: i for i, t in enumerate(names)}
    T = np.zeros((len(topics), len(names)))
    for q, t in enumerate(topics):
        if t in pos:
            T[q, pos[t]] = 1.0
    return T


def kill_matrices(g: pd.DataFrame, col: str, n: int) -> dict:
    """One layout's per-question means of `col`: healthy h (n,), failed F (sets, n), traffic weights w (n,).
    Weights = how often each question was asked (1 per pass with uniform traffic; Zipf traffic repeats some)."""
    h, w = np.zeros(n), np.zeros(n)
    hq = g[g["phase"] == "healthy"].groupby("q")[col]
    m, c = hq.mean(), hq.size()
    h[m.index.to_numpy()] = m.to_numpy()
    w[c.index.to_numpy()] = c.to_numpy()
    failed = g[g["phase"] == "failed"]
    sets, rows = [], []
    for ks, gs in failed.groupby("kill_set"):
        x = gs.groupby("q")[col].mean()
        row = np.zeros(n)
        row[x.index.to_numpy()] = x.to_numpy()
        sets.append(ks)
        rows.append(row)
    return {"h": h, "F": np.array(rows) if rows else np.zeros((0, n)), "w": w, "sets": sets}


def topic_means(V: np.ndarray, wc: np.ndarray, T: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return (V @ (wc[:, None] * T)) / (wc @ T)


def kill_stats(M: dict, T: np.ndarray, mult: np.ndarray) -> dict:
    """The kill-set report's metrics from per-question matrices, with questions reweighted by `mult`
    (ones = the point estimate; a resample's counts = one bootstrap replicate)."""
    wc = M["w"] * mult
    tot = wc.sum()
    out = {"healthy": float(M["h"] @ wc / tot),
           "topic_p10_healthy": float(np.nanpercentile(topic_means(M["h"][None, :], wc, T)[0], 10))}
    if len(M["F"]):
        failed = float((M["F"] @ wc).mean() / tot)
        tm = topic_means(M["F"], wc, T)
        out.update(failed=failed, loss=out["healthy"] - failed,
                   topic_p10=float(np.nanpercentile(tm, 10, axis=1).mean()),
                   topic_worst=float(np.nanmin(tm, axis=1).mean()))
    return out


def bootstrap(mats: dict[str, dict], T: np.ndarray, C: np.ndarray, level: float = LEVEL) -> dict:
    """Point estimates and normal bootstrap intervals per layout, for paired differences between layouts (later
    layout minus earlier, e.g. hybrid - semantic), and for the share of the semantic-to-hash gap the hybrid
    closes on the topic metrics."""
    ones = np.ones(T.shape[0])
    point = {L: kill_stats(M, T, ones) for L, M in mats.items()}
    reps = {L: [kill_stats(M, T, C[b]) for b in range(len(C))] for L, M in mats.items()}

    out = {"layouts": {L: {k: interval(point[L][k], [r[k] for r in reps[L]], level) for k in point[L]} for L in mats},
           "pairs": {}, "gap_closed": None, "n_boot": len(C), "level": level}
    names = list(mats)[::-1]  # [hash, semantic, hybrid] -> hybrid-semantic, hybrid-hash, semantic-hash
    for i, A in enumerate(names):
        for B in names[i + 1:]:
            keys = [k for k in point[A] if k in point[B]]
            out["pairs"][f"{A}-{B}"] = {
                k: interval(point[A][k] - point[B][k], [ra[k] - rb[k] for ra, rb in zip(reps[A], reps[B])], level)
                for k in keys}
    if {"hash", "semantic", "hybrid"} <= set(mats) and "topic_p10" in point["hybrid"]:
        def closed(h, s, y, k):
            gap = h[k] - s[k]
            return (y[k] - s[k]) / gap if abs(gap) > 1e-9 else float("nan")
        out["gap_closed"] = {
            k: interval(closed(point["hash"], point["semantic"], point["hybrid"], k),
                        [closed(h, s, y, k) for h, s, y in zip(reps["hash"], reps["semantic"], reps["hybrid"])], level)
            for k in GAP_KEYS}
    return out


def fmt_ci(x, spec: str = ".3f", pct: bool = False) -> str:
    """'0.618 [0.601, 0.634]' (or percentages)."""
    est, lo, hi = x
    if pct:
        est, lo, hi = 100 * est, 100 * lo, 100 * hi
        spec = ".0f"
    if not np.isfinite(est):
        return "-"
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return f"{est:{spec}}"
    tail = "%" if pct else ""
    return f"{est:{spec}}{tail} [{lo:{spec}}, {hi:{spec}}]{tail}"
