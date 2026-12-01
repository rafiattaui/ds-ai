"""Partition chunks into S shards: semantic (spherical k-means) or hash (the industry default).

Semantic shards come with centroids; the router sends a query to the m shards with the most similar
centroid. Hash shards have no centroids: every query must go to all S shards (scatter-gather).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np


@dataclass
class Shards:
    kind: str  # "semantic" | "hash"
    assign: np.ndarray  # (n_chunks,) shard id per chunk
    centroids: np.ndarray | None  # (S, d) unit vectors, semantic only

    @property
    def S(self) -> int:
        return int(self.assign.max()) + 1

    @property
    def sizes(self) -> np.ndarray:
        return np.bincount(self.assign, minlength=self.S)

    def route_order(self, queries: np.ndarray) -> np.ndarray:
        """(n_queries, S) shard ids, best first. Hash has no routing: every query sees ids in fixed order."""
        if self.centroids is None:
            return np.tile(np.arange(self.S), (len(queries), 1))
        return np.argsort(-(queries @ self.centroids.T), axis=1, kind="stable")


def kmeans(vectors: np.ndarray, S: int, seed: int, iters: int, max_points_per_centroid: int) -> Shards:
    km = faiss.Kmeans(
        vectors.shape[1], S, niter=iters, seed=seed, spherical=True,
        max_points_per_centroid=max_points_per_centroid, verbose=False,
    )
    km.train(vectors)
    _, a = km.index.search(vectors, 1)
    centroids = km.centroids / np.linalg.norm(km.centroids, axis=1, keepdims=True)
    return Shards("semantic", a[:, 0].astype(np.int64), centroids.astype(np.float32))


def stable_hash(x: np.ndarray) -> np.ndarray:
    """Public alias: stable 64-bit hash of integer ids."""
    return _splitmix64(np.asarray(x))


def _splitmix64(x: np.ndarray) -> np.ndarray:
    """Stable 64-bit hash (same result on every platform and run, unlike Python's hash())."""
    with np.errstate(over="ignore"):
        z = x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def hash_shards(chunk_ids: np.ndarray, S: int) -> Shards:
    return Shards("hash", (_splitmix64(chunk_ids) % np.uint64(S)).astype(np.int64), None)


def load_or_build(out: Path, vectors: np.ndarray, kind: str, S: int, cfg: dict) -> Shards:
    """Cache shards in data/<run>/shards_<kind>_S<S>_seed<seed>.npz so every sim script sees the same ones."""
    seed = cfg["seed"]
    path = out / f"shards_{kind}_S{S}_seed{seed}.npz"
    if path.exists():
        z = np.load(path)
        return Shards(kind, z["assign"], z["centroids"] if "centroids" in z else None)
    if kind == "semantic":
        sc = cfg["sharding"]
        sh = kmeans(vectors, S, seed, sc["kmeans_iters"], sc["max_points_per_centroid"])
        np.savez(path, assign=sh.assign, centroids=sh.centroids)
    elif kind == "hash":
        sh = hash_shards(np.arange(len(vectors)), S)
        np.savez(path, assign=sh.assign)
    else:
        raise ValueError(kind)
    return sh
