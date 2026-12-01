"""Exact (brute-force) top-k: the ground truth every recall@k is measured against."""

from __future__ import annotations

import numpy as np
import torch


def exact_topk(queries: np.ndarray, corpus: np.ndarray, k: int, device: str, batch: int = 1024):
    """Return (ids, scores), each (n_queries, k), sorted by descending cosine similarity."""
    X = torch.from_numpy(corpus).to(device)
    ids, scores = [], []
    for i in range(0, len(queries), batch):
        Q = torch.from_numpy(queries[i : i + batch]).to(device)
        s, j = torch.topk(Q @ X.T, k, dim=1)
        ids.append(j.cpu().numpy())
        scores.append(s.cpu().numpy())
    return np.concatenate(ids).astype(np.int64), np.concatenate(scores).astype(np.float32)


def gold_hit_rate(truth_ids: np.ndarray, chunk_doc: np.ndarray, gold_doc: np.ndarray) -> float:
    """Share of queries whose gold abstract appears in their exact top-k (upper bound for retrieval)."""
    return float((chunk_doc[truth_ids] == gold_doc[:, None]).any(axis=1).mean())
