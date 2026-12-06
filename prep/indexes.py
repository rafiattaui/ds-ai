"""FAISS HNSW indexes for shards and backup pieces (inner product on unit vectors = cosine).

FAISS instead of hnswlib: faiss-cpu ships aarch64 wheels, hnswlib needs a compiler on every machine.
Each index is wrapped in an IndexIDMap so searches return global chunk ids, ready to merge.
"""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np


def set_threads(n: int | None) -> None:
    """None = all cores. Multithreaded HNSW builds can differ slightly run to run; use 1 for bit-exact graphs."""
    if n:
        faiss.omp_set_num_threads(n)


def build(vectors: np.ndarray, ids: np.ndarray, M: int, ef_construction: int, ef_search: int) -> faiss.Index:
    hnsw = faiss.IndexHNSWFlat(vectors.shape[1], M, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = ef_construction
    hnsw.hnsw.efSearch = ef_search
    index = faiss.IndexIDMap(hnsw)
    if len(ids):
        index.add_with_ids(np.ascontiguousarray(vectors, dtype=np.float32), np.asarray(ids, dtype=np.int64))
    return index


def save(index: faiss.Index, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))


def load(path: Path, ef_search: int | None = None) -> faiss.Index:
    index = faiss.read_index(str(path))
    if ef_search is not None:
        set_ef(index, ef_search)
    return index


def set_ef(index: faiss.Index, ef_search: int) -> None:
    faiss.downcast_index(index.index).hnsw.efSearch = ef_search


def search(index: faiss.Index, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """(scores, chunk ids), each (n, k); ids are -1 where the index holds fewer than k vectors."""
    if index.ntotal == 0:
        n = len(queries)
        return np.full((n, k), -np.inf, np.float32), np.full((n, k), -1, np.int64)
    return index.search(np.ascontiguousarray(queries, dtype=np.float32), k)


def export_vectors(index: faiss.Index) -> tuple[np.ndarray, np.ndarray]:
    """(chunk ids, vectors) stored in an IDMap-wrapped HNSW index, so another node can rebuild it."""
    ids = faiss.vector_to_array(index.id_map).astype(np.int64)
    inner = faiss.downcast_index(index.index)
    if inner.ntotal == 0:
        return ids, np.zeros((0, inner.d), np.float32)
    return ids, inner.reconstruct_n(0, inner.ntotal)


def merge_topk(scores: list[np.ndarray], ids: list[np.ndarray], k: int) -> tuple[np.ndarray, np.ndarray]:
    """Merge per-shard results for ONE query into a global top-k (duplicates from replicas removed)."""
    s = np.concatenate(scores)
    i = np.concatenate(ids)
    keep = i >= 0
    s, i = s[keep], i[keep]
    order = np.argsort(-s, kind="stable")
    _, first = np.unique(i[order], return_index=True)
    order = order[np.sort(first)][:k]
    return s[order], i[order]
