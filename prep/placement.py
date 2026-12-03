"""Place shard copies on nodes.

Rules, in priority order:
1. Anti-affinity (hard): no two copies of a shard on one node, so r_s <= N.
2. Semantic anti-affinity (soft): a shard and its fallback neighbour never share a node. If no node
   satisfies it, the rule is relaxed for that copy and the relaxation is counted (reported, not hidden).
3. Least-loaded node first: by query load (w_s / r_s per copy), then stored vectors, then node id.

Shards are placed largest-first (most copies, then most vectors), the usual greedy bin-packing order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Placement:
    nodes: list[list[int]]  # nodes[s] = node ids holding a copy of shard s
    node_storage: np.ndarray  # vectors stored per node
    node_load: np.ndarray  # expected query load per node
    relaxed: int  # copies placed in violation of semantic anti-affinity

    def shards_on(self, node: int) -> list[int]:
        return [s for s, ns in enumerate(self.nodes) if node in ns]

    def available(self, dead) -> np.ndarray:
        """Bool per shard: at least one copy on a live node."""
        dead = set(dead)
        return np.array([any(n not in dead for n in ns) for ns in self.nodes])

    def imbalance(self) -> float:
        """Max / mean node query load (1.0 = perfect)."""
        return float(self.node_load.max() / self.node_load.mean())


def stripe_backups(assign: np.ndarray, homes: np.ndarray, backed: np.ndarray, n_nodes: int) -> np.ndarray:
    """Interleaved declustering of backup copies (hybrid layout).

    The backup of each backed shard is split by hash(chunk id) into N-1 pieces, one on every node
    except the shard's home. Losing the home node then costs nothing (all pieces survive), and losing
    k nodes costs a shard only the pieces on those nodes, never the whole shard.

    assign[c] = shard of chunk c; homes[s] = home node of shard s; backed[s] = shard s has a backup.
    Returns the backup node per chunk, or -1 for chunks whose shard has no backup.
    """
    from prep.sharding import stable_hash

    if n_nodes < 2:
        raise ValueError("striped backups need at least 2 nodes")
    h = (stable_hash(np.arange(len(assign))) % np.uint64(n_nodes - 1)).astype(np.int64)  # 0..N-2
    home = np.asarray(homes)[assign]
    node = h + (h >= home)  # skip the home node: maps 0..N-2 onto the N-1 other nodes
    node[~np.asarray(backed)[assign]] = -1
    return node


def place_hybrid(assign: np.ndarray, r, sizes, n_nodes: int, *, load=None) -> tuple["Placement", np.ndarray]:
    """Hybrid layout from an allocation r (same storage accounting as replicas: sum r_s * c_s):
        r_s = 1   primary only
        r_s = 2   primary + backup striped over the other N-1 nodes (interleaved declustering)
        r_s >= 3  primary + striped backup + (r_s - 2) extra FULL replicas (for hot-shard load)
    Returns (placement of full copies, primary first; backup node per chunk or -1)."""
    r = np.asarray(r, dtype=np.int64)
    full = np.where(r >= 3, r - 1, 1)
    pl = place(full, sizes, n_nodes, load=load)
    homes = np.array([ns[0] for ns in pl.nodes])
    return pl, stripe_backups(assign, homes, r >= 2, n_nodes)


def fallback_neighbours(centroids: np.ndarray) -> np.ndarray:
    """For each shard, the shard with the most similar centroid (cosine). Fixed per shard."""
    c = centroids / np.linalg.norm(centroids, axis=1, keepdims=True)
    sim = c @ c.T
    np.fill_diagonal(sim, -np.inf)
    return sim.argmax(axis=1)


def place(
    r,
    sizes,
    n_nodes: int,
    *,
    load=None,
    neighbours=None,
    semantic_anti_affinity: bool = False,
) -> Placement:
    """load[s] = total query share of shard s (split evenly over its copies); defaults to its size."""
    r = np.asarray(r, dtype=np.int64)
    sizes = np.asarray(sizes, dtype=np.int64)
    if np.any(r > n_nodes):
        raise ValueError(f"anti-affinity needs r_s <= N={n_nodes}; got max r_s={r.max()}")
    if semantic_anti_affinity and neighbours is None:
        raise ValueError("semantic anti-affinity needs neighbours")
    load = sizes.astype(float) if load is None else np.asarray(load, dtype=float)

    S = len(r)
    conflicts = [set() for _ in range(S)]
    if semantic_anti_affinity:
        for s, t in enumerate(neighbours):
            if s != t:
                conflicts[s].add(int(t))
                conflicts[int(t)].add(s)

    nodes: list[list[int]] = [[] for _ in range(S)]
    on_node: list[set[int]] = [set() for _ in range(n_nodes)]
    node_storage = np.zeros(n_nodes, dtype=np.int64)
    node_load = np.zeros(n_nodes)
    relaxed = 0

    for s in sorted(range(S), key=lambda s: (-r[s], -sizes[s], s)):
        per_copy = load[s] / r[s]
        for _ in range(r[s]):
            cands = [n for n in range(n_nodes) if n not in nodes[s]]
            if semantic_anti_affinity:
                ok = [n for n in cands if not (conflicts[s] & on_node[n])]
                if ok:
                    cands = ok
                else:
                    relaxed += 1
            n = min(cands, key=lambda n: (node_load[n], node_storage[n], n))
            nodes[s].append(n)
            on_node[n].add(s)
            node_storage[n] += sizes[s]
            node_load[n] += per_copy

    return Placement(nodes=nodes, node_storage=node_storage, node_load=node_load, relaxed=relaxed)
