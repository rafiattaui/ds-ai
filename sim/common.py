"""Shared simulation helpers: loading, routing under failures, recall, skew weights, stats, logging.

Retrieval is simulated exactly from the deep ground truth: the true top-k among any set of reachable
shards is the first k entries of the exact top-k_deep list that fall in those shards. So recall@k is
the share of the true top-k whose shard was contacted, with no re-searching.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from prep.config import run_header
from prep.data import NO_TOPIC, OTHER_TOPIC

BACKGROUND_TOPICS = {NO_TOPIC, OTHER_TOPIC}


@dataclass
class QuerySet:
    name: str
    vectors: np.ndarray  # (n, d)
    truth: np.ndarray  # (n, k) exact top-k chunk ids
    deep: np.ndarray  # (n, k_deep) exact top-k_deep chunk ids
    gold_doc: np.ndarray  # (n,)
    topic: np.ndarray  # (n,) str


@dataclass
class Corpus:
    chunk_doc: np.ndarray
    vectors: np.ndarray
    test: QuerySet
    warmup: QuerySet
    topics: np.ndarray  # every topic in the corpus (shared Zipf rank order)


def load(out: Path) -> Corpus:
    chunks = pd.read_parquet(out / "chunks.parquet", columns=["doc_id", "topic"])

    def qs(name, fname):
        df = pd.read_parquet(out / f"{name}.parquet")
        return QuerySet(
            name,
            np.load(out / f"{name}_vectors.npy"),
            np.load(out / f"{fname}.npy"),
            np.load(out / f"{fname}_deep.npy"),
            df["gold_doc"].to_numpy(),
            df["topic"].to_numpy(),
        )

    return Corpus(chunks["doc_id"].to_numpy(), np.load(out / "vectors.npy"),
                  qs("test", "ground_truth"), qs("warmup", "warmup_truth"),
                  np.array(sorted(chunks["topic"].unique())))


def contacted(order: np.ndarray, m, available: np.ndarray | None = None) -> np.ndarray:
    """(n, S) bool: each query contacts its first m AVAILABLE shards in routing order.
    With some shards down, the next-closest shards take their place (natural fallback).
    m may be an int or a per-query array."""
    n, S = order.shape
    av = np.ones(S, bool) if available is None else available
    av_in_order = av[order]
    m = np.asarray(m).reshape(-1, 1) if np.ndim(m) else m
    pick = av_in_order & (np.cumsum(av_in_order, axis=1) <= m)
    mask = np.zeros((n, S), bool)
    rows = np.broadcast_to(np.arange(n)[:, None], order.shape)
    mask[rows[pick], order[pick]] = True
    return mask


def recall(mask: np.ndarray, truth_shards: np.ndarray, truth_alive: np.ndarray | None = None) -> np.ndarray:
    """(n,) recall@k: share of each query's true top-k that lives in a contacted shard.
    truth_alive (n, k) marks chunks still stored somewhere live (hybrid layouts lose parts of shards)."""
    hit = mask[np.arange(len(mask))[:, None], truth_shards]
    if truth_alive is not None:
        hit = hit & truth_alive
    return hit.mean(axis=1)


def gold_hit(mask: np.ndarray, deep_shards: np.ndarray, deep_ids: np.ndarray, chunk_doc: np.ndarray,
             gold_doc: np.ndarray, k: int, deep_alive: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """(n,) whether the gold abstract is in the top-k over contacted shards, and the share of queries
    whose deep list had fewer than k reachable entries (those are undercounted)."""
    reach = mask[np.arange(len(mask))[:, None], deep_shards]
    if deep_alive is not None:
        reach = reach & deep_alive
    first_k = reach & (np.cumsum(reach, axis=1) <= k)
    hit = (first_k & (chunk_doc[deep_ids] == gold_doc[:, None])).any(axis=1)
    short = float((reach.sum(axis=1) < k).mean())
    return hit, short


def work(mask: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """(n,) share of all stored vectors that sit in contacted shards (proxy for search cost)."""
    return (mask @ sizes) / sizes.sum()


def zipf_weights(topics: np.ndarray, a: float, seed: int, universe=None) -> np.ndarray:
    """Per-query weights. a=0: every query equal. a>0: real topics get mass ∝ rank^-a in a seeded random
    rank order (so the hottest topic is not just the largest); background topics get the coldest rank's
    mass. Mass is split evenly over a topic's queries.

    Pass the same `universe` (all corpus topics) for warm-up and test so both share one rank order:
    the topic that is hot in warm-up is hot in test."""
    if a == 0:
        return np.full(len(topics), 1.0 / len(topics))
    real = sorted(t for t in set(topics if universe is None else universe) if t not in BACKGROUND_TOPICS)
    ranks = np.random.default_rng(seed).permutation(len(real)) + 1
    mass = {t: float(r) ** -a for t, r in zip(real, ranks)}
    cold = min(mass.values()) if mass else 1.0
    counts = pd.Series(topics).value_counts()
    w = np.array([mass.get(t, cold) / counts[t] for t in topics])
    return w / w.sum()


def smallest_m(order, truth_shards, target: float, weights=None) -> int:
    S = order.shape[1]
    for m in range(1, S + 1):
        if np.average(recall(contacted(order, m), truth_shards), weights=weights) >= target:
            return m
    return S


def cv(x) -> float:
    x = np.asarray(x, float)
    return float(x.std() / x.mean()) if x.mean() else 0.0


def gini(x) -> float:
    x = np.sort(np.asarray(x, float))
    if x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def top_share(x, frac: float = 0.2) -> float:
    """Share of the total held by the top `frac` of entries."""
    x = np.sort(np.asarray(x, float))[::-1]
    return float(x[: max(1, int(round(frac * len(x))))].sum() / x.sum()) if x.sum() else 0.0


class Jsonl:
    """Results file whose first line is the run header (config + git commit)."""

    def __init__(self, path: Path, cfg: dict, step: str, **extra):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = path.open("w", encoding="utf-8")
        self.write(run_header(cfg, step, **extra))

    def write(self, row: dict) -> None:
        self.f.write(json.dumps(row, default=_jsonable) + "\n")
        self.f.flush()

    def close(self) -> None:
        self.f.close()


def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
