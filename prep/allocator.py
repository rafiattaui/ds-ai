"""Replica allocation under a fixed storage budget, plus the failure-probability loss models.

Budget is measured in stored VECTORS (not copies), because k-means shards have unequal sizes.

Model: each node fails independently with probability p; a shard with r_s copies on distinct nodes
is lost with probability p^r_s. Expected recall loss L = sum_s w_s * u_s * p^r_s, per-copy load w_s / r_s.

Greedy: start every shard at r_min copies, then repeatedly add the copy with the best gain per stored
vector until the budget is used:
    gain_s = (v_s * (p^r - p^(r+1)) + beta * (w_s/r - w_s/(r+1))) / c_s
where v_s = w_s*u_s (smart), w_s (popularity-only) or u_s (irreplaceability-only).
"""

from __future__ import annotations

from math import comb

import numpy as np

MODES = ("uniform", "popularity", "irreplaceability", "smart")


def budget_from_factor(sizes, factor: float) -> int:
    """Budget in vectors for a storage multiple of the corpus, e.g. 2.0 -> twice the corpus."""
    return int(round(factor * int(np.sum(sizes))))


def allocate(
    sizes,
    budget: int,
    *,
    mode: str,
    w=None,
    u=None,
    p: float = 0.1,
    beta: float = 0.0,
    r_min: int = 1,
    r_max: int | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Return copies per shard. sum(r * sizes) <= budget; r_min <= r <= r_max."""
    sizes = np.asarray(sizes, dtype=np.int64)
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if np.any(sizes <= 0):
        raise ValueError("shard sizes must be positive")
    r_max = np.iinfo(np.int64).max if r_max is None else r_max
    if not 1 <= r_min <= r_max:
        raise ValueError("need 1 <= r_min <= r_max")
    total = int(sizes.sum())
    if budget < r_min * total:
        raise ValueError(f"budget {budget} < r_min * corpus ({r_min * total})")

    if mode == "uniform":
        return _uniform(sizes, budget, r_min, r_max, seed)

    S = len(sizes)
    w = np.zeros(S) if w is None else np.asarray(w, dtype=float)
    if mode in ("popularity", "smart") and not w.any():
        raise ValueError(f"mode {mode!r} needs w")
    if mode in ("irreplaceability", "smart") and u is None:
        raise ValueError(f"mode {mode!r} needs u")
    value = {"popularity": lambda: w, "irreplaceability": lambda: np.asarray(u, float),
             "smart": lambda: w * np.asarray(u, float)}[mode]()

    r = np.full(S, r_min, dtype=np.int64)
    remaining = budget - r_min * total
    while True:
        feasible = (r < r_max) & (sizes <= remaining)
        if not feasible.any():
            return r
        gain = (value * (p**r - p ** (r + 1)) + beta * (w / r - w / (r + 1))) / sizes
        gain[~feasible] = -np.inf
        s = int(np.argmax(gain))  # ties -> lowest shard id, deterministic
        r[s] += 1
        remaining -= int(sizes[s])


def _uniform(sizes, budget, r_min, r_max, seed) -> np.ndarray:
    """Same copies everywhere; leftover budget gives +1 copy to a seeded random subset (e.g. 1.5x -> ~half get 2)."""
    total = int(sizes.sum())
    base = max(r_min, min(budget // total, r_max))
    r = np.full(len(sizes), base, dtype=np.int64)
    remaining = budget - base * total
    for s in np.random.default_rng(seed).permutation(len(sizes)):
        if r[s] < r_max and sizes[s] <= remaining:
            r[s] += 1
            remaining -= int(sizes[s])
    return r


def storage(r, sizes) -> int:
    return int(np.sum(np.asarray(r) * np.asarray(sizes)))


def loss_independent(w, u, r, p: float) -> float:
    """Expected recall loss when every node fails independently with probability p."""
    return float(np.sum(np.asarray(w) * np.asarray(u) * p ** np.asarray(r, dtype=float)))


def prob_all_copies_lost(r: int, n_nodes: int, k_dead: int) -> float:
    """P(all r copies lost) when exactly k_dead of n_nodes die at once, chosen uniformly at random.
    Copies sit on distinct nodes (anti-affinity), so this is hypergeometric: C(N-r, k-r) / C(N, k)."""
    if r > k_dead:
        return 0.0
    return comb(n_nodes - r, k_dead - r) / comb(n_nodes, k_dead)


def loss_k_failures(w, u, r, n_nodes: int, k_dead: int) -> float:
    """Expected recall loss when exactly k_dead random nodes fail together."""
    probs = np.array([prob_all_copies_lost(int(x), n_nodes, k_dead) for x in r])
    return float(np.sum(np.asarray(w) * np.asarray(u) * probs))
