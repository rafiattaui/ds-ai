"""Bootstrap intervals (analysis/stats.py) and the H5 statistics of analysis/rag_accuracy.py, on synthetic logs."""

import numpy as np
import pandas as pd
import pytest

from analysis import stats
from analysis.rag_accuracy import h5

TOPICS = np.repeat([f"t{i}" for i in range(6)], 10)  # 60 questions, 6 topics of 10
BG = {"(other)"}
SETS = [(0, 1), (0, 2), (1, 2)]


def synthetic(fail_recall: dict[str, callable], seed: int = 0) -> pd.DataFrame:
    """Log rows: every question once healthy (recall 1) and once per failure set (recall from a rule)."""
    rng = np.random.default_rng(seed)
    rows = []
    for L, rule in fail_recall.items():
        for q in range(len(TOPICS)):
            rows.append({"layout": L, "phase": "healthy", "kill_set": (), "q": q, "recall": 1.0})
            for ks in SETS:
                rows.append({"layout": L, "phase": "failed", "kill_set": ks, "q": q,
                             "recall": float(np.clip(rule(TOPICS[q], ks) + rng.normal(0, 0.02), 0, 1))})
    return pd.DataFrame(rows)


# hash loses a little everywhere; semantic wipes two topics; the hybrid keeps half of what semantic loses there
RULES = {"hash": lambda t, ks: 0.8,
         "semantic": lambda t, ks: 0.2 if t in ("t0", "t1") else 0.95,
         "hybrid": lambda t, ks: 0.5 if t in ("t0", "t1") else 0.95}


def test_resample_counts_keep_every_stratum_size():
    C = stats.resample_counts(TOPICS, n_boot=50, seed=1)
    assert C.shape == (50, 60) and np.all(C.sum(axis=1) == 60)
    for t in np.unique(TOPICS):
        assert np.all(C[:, TOPICS == t].sum(axis=1) == 10)


def test_point_estimates_match_a_direct_computation():
    df = synthetic(RULES)
    T = stats.topic_matrix(TOPICS, BG)
    for L, g in df.groupby("layout"):
        got = stats.kill_stats(stats.kill_matrices(g, "recall", len(TOPICS)), T, np.ones(len(TOPICS)))
        f = g[g["phase"] == "failed"]
        per_set = [gs.groupby(TOPICS[gs["q"]])["recall"].mean() for _, gs in f.groupby("kill_set")]
        assert got["healthy"] == pytest.approx(1.0)
        assert got["failed"] == pytest.approx(f["recall"].mean())
        assert got["loss"] == pytest.approx(1.0 - f["recall"].mean())
        assert got["topic_p10"] == pytest.approx(np.mean([np.percentile(p, 10) for p in per_set]))
        assert got["topic_worst"] == pytest.approx(np.mean([p.min() for p in per_set]))


def test_paired_intervals_and_gap_closed():
    df = synthetic(RULES)
    mats = {L: stats.kill_matrices(g, "recall", len(TOPICS)) for L, g in df.groupby("layout", sort=False)}
    ci = stats.bootstrap(mats, stats.topic_matrix(TOPICS, BG), stats.resample_counts(TOPICS, n_boot=200))
    assert list(ci["pairs"]) == ["hybrid-semantic", "hybrid-hash", "semantic-hash"]
    for pair in ci["pairs"].values():
        for est, lo, hi in pair.values():
            assert lo - 1e-9 <= est <= hi + 1e-9
    est, lo, hi = ci["pairs"]["hybrid-semantic"]["topic_worst"]
    assert est == pytest.approx(0.3, abs=0.03) and lo > 0  # clearly better on the wiped topics
    closed = ci["gap_closed"]["topic_worst"]
    assert closed[0] == pytest.approx(0.5, abs=0.06)  # (0.5 - 0.2) / (0.8 - 0.2)
    assert stats.fmt_ci(closed, pct=True).endswith("%")


def test_h5_finds_accuracy_following_recall():
    df = synthetic(RULES)
    rng = np.random.default_rng(2)
    df["correct"] = (rng.random(len(df)) < 0.35 + 0.6 * df["recall"]).astype(float)  # accuracy rises with recall
    out = h5(df, TOPICS, stats.resample_counts(TOPICS, n_boot=100))
    assert out["cells"] == 3 * len(SETS) * 6
    assert out["pearson_drop"] > 0.5 and out["pearson_drop_ci"][0] > 0.2
    low, high = out["bands"][0], out["bands"][-1]
    assert low["accuracy"] < high["accuracy"]


def test_interval_is_centred_on_the_estimate_even_when_replicates_are_biased():
    rng = np.random.default_rng(0)
    reps = rng.normal(0.30, 0.02, 2000)  # replicates sit below the estimate, as for a minimum of noisy means
    est, lo, hi = stats.interval(0.35, reps)
    assert lo < est < hi and (est - lo) == pytest.approx(hi - est)
    assert hi - lo == pytest.approx(2 * 1.96 * 0.02, rel=0.05)
    assert np.percentile(reps, 97.5) < 0.35  # a percentile interval would exclude the estimate
    assert np.isnan(stats.interval(0.3, [np.nan])[1])
