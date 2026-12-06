import numpy as np
import pytest

from prep.placement import fallback_neighbours, place, stripe_backups


def test_stripes_never_on_home_and_spread_evenly():
    N, S = 4, 3
    assign = np.repeat(np.arange(S), 3000)
    homes = np.array([0, 2, 3])
    stripe = stripe_backups(assign, homes, np.array([True, True, False]), N)
    for s in (0, 1):
        nodes = stripe[assign == s]
        assert homes[s] not in nodes
        counts = np.bincount(nodes, minlength=N)
        others = [n for n in range(N) if n != homes[s]]
        assert counts[others].min() > 0.9 * counts[others].max()  # ~1/(N-1) each
    assert (stripe[assign == 2] == -1).all()  # not backed


def test_stripe_survives_home_failure():
    assign = np.zeros(1000, dtype=np.int64)
    stripe = stripe_backups(assign, np.array([1]), np.array([True]), 4)
    # Home (node 1) dead: every vector still has a live backup piece.
    assert (stripe != 1).all() and (stripe >= 0).all()


def test_anti_affinity_and_copy_counts():
    r = np.array([3, 2, 2, 1, 1, 1])
    pl = place(r, np.full(6, 10), 4)
    for s, ns in enumerate(pl.nodes):
        assert len(ns) == r[s]
        assert len(set(ns)) == len(ns)
    assert pl.node_storage.sum() == (r * 10).sum()


def test_too_many_copies_raises():
    with pytest.raises(ValueError):
        place([5], [10], 4)


def test_least_loaded_balances_storage():
    pl = place(np.full(8, 2), np.full(8, 10), 4)
    assert pl.node_storage.max() - pl.node_storage.min() <= 10


def test_query_load_balanced_by_copies():
    # Hot shard 0 has 4 copies; its load spreads, so imbalance stays low.
    load = np.array([0.6, 0.1, 0.1, 0.1, 0.1])
    pl = place([4, 1, 1, 1, 1], np.full(5, 10), 4, load=load)
    assert pl.imbalance() < 1.6


def test_semantic_anti_affinity_holds_when_feasible():
    neighbours = np.array([1, 0, 3, 2])
    pl = place(np.full(4, 2), np.full(4, 10), 4, neighbours=neighbours, semantic_anti_affinity=True)
    assert pl.relaxed == 0
    for s, t in enumerate(neighbours):
        assert not set(pl.nodes[s]) & set(pl.nodes[t])


def test_semantic_anti_affinity_relaxes_when_impossible():
    # 2 nodes, 2 copies each: neighbours must share a node.
    pl = place([2, 2], [10, 10], 2, neighbours=np.array([1, 0]), semantic_anti_affinity=True)
    assert pl.relaxed > 0
    assert all(len(set(ns)) == 2 for ns in pl.nodes)


def test_available():
    pl = place([2, 1], [10, 10], 2)
    alone = pl.nodes[1][0]
    avail = pl.available({alone})
    assert avail[0] and not avail[1]


def test_fallback_neighbours():
    c = np.array([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9]], dtype=float)
    assert fallback_neighbours(c).tolist() == [1, 0, 3, 2]


def test_uniform_two_copies_form_mirrored_pairs():
    """Greedy least-loaded placement of 2 copies per shard pairs nodes (0,1), (2,3), ...: both members of a
    pair always have equal load and storage, so every shard lands on one pair. heal_N8 relies on this."""
    rng = np.random.default_rng(0)
    for sizes in (np.full(32, 100), rng.integers(50, 500, size=32)):
        p = place(np.full(32, 2), sizes, 8)
        assert {tuple(sorted(c)) for c in p.nodes} <= {(0, 1), (2, 3), (4, 5), (6, 7)}
