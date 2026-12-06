"""Router: planning rules (pure) and a full round trip through real node apps, including a node dying."""

import asyncio
import json
import random

import httpx
import numpy as np
import pytest

from node.app import create_app
from prep.export import build_files
from prep.placement import place, place_hybrid
from prep.sharding import Shards
from router.core import Router, Runtime, ShardInfo, merge_topk, plan_query

RT = Runtime()
RNG = random.Random(0)

# ------------------------------------------------------------------ planning (pure)

# 4 shards, 3 nodes. Replicated layout: two full copies each. Hybrid: one copy + pieces on the other nodes.
REPL = [ShardInfo([0, 1], []), ShardInfo([1, 2], []), ShardInfo([2, 0], []), ShardInfo([0, 1], [])]
HYB = [ShardInfo([0], [1, 2]), ShardInfo([1], [0, 2]), ShardInfo([2], [0, 1]), ShardInfo([0], [1, 2])]


def test_healthy_plan_takes_m_closest_full_copies():
    p = plan_query([3, 1, 0, 2], 2, {0, 1, 2}, REPL, RT, {}, RNG)
    assert [s for s, _ in p.full] == [3, 1] and not p.degraded and not p.lost


def test_dead_copy_uses_the_other_replica():
    p = plan_query([1], 1, {0, 2}, REPL, RT, {}, RNG)  # node 1 dead; shard 1 also on node 2
    assert p.full == [(1, 2)]


# 4 nodes, hybrid; shards 0 and 3 both have their home on node 0.
HYB4 = [ShardInfo([0], [1, 2, 3]), ShardInfo([1], [0, 2, 3]), ShardInfo([2], [0, 1, 3]), ShardInfo([0], [1, 2, 3])]


def test_hybrid_dead_home_with_all_pieces_alive_is_degraded_but_complete():
    p = plan_query([0, 1, 2, 3], 2, {1, 2}, HYB, RT, {}, RNG)  # node 0 dead; shard 0's pieces on 1, 2 alive
    assert p.degraded == [(0, [1, 2])]
    assert [s for s, _ in p.full] == [1]  # complete from its pieces: no extra shard


def test_hybrid_partial_shard_widens_fanout():
    p = plan_query([0, 1, 2, 3], 2, {1, 2}, HYB4, RT, {}, RNG)  # nodes 0 and 3 dead: shard 0 lost a piece
    assert p.degraded == [(0, [1, 2])]
    assert [s for s, _ in p.full] == [1, 2]  # m=2 plus one extra slot for the partial shard


def test_extra_shards_do_not_cascade():
    # Nodes 0 and 3 dead: shards 0 and 3 are both partial. Only shard 0 is in the normal m=1, so exactly one
    # extra slot is added; the extra shard (3) being partial does not add another.
    p = plan_query([0, 3, 1, 2], 1, {1, 2}, HYB4, RT, {}, RNG)
    assert [s for s, _ in p.degraded] == [0, 3] and p.full == []


def test_lost_shard_replaced_by_next_with_fallback_only():
    lost_all = [ShardInfo([0], []), ShardInfo([1], []), ShardInfo([2], [])]
    p = plan_query([0, 1, 2], 2, {1, 2}, lost_all, RT, {}, RNG)
    assert p.lost == [0] and [s for s, _ in p.full] == [1, 2]
    p = plan_query([0, 1, 2], 2, {1, 2}, lost_all, Runtime(fallback=False), {}, RNG)
    assert p.lost == [0] and [s for s, _ in p.full] == [1]  # the lost shard used up its slot


def test_degraded_path_off_means_lost():
    p = plan_query([0], 1, {1, 2}, HYB, Runtime(degraded_path=False, fallback=False), {}, RNG)
    assert p.lost == [0] and not p.degraded


def test_p2c_prefers_less_busy_copy():
    p = plan_query([0], 1, {0, 1}, REPL, RT, {0: 5, 1: 0}, random.Random(1))
    assert p.full == [(0, 1)]


def test_skip_and_requests_grouping():
    p = plan_query([0, 1, 2], 3, {0, 1, 2}, HYB, RT, {}, RNG, skip={1})
    assert [s for s, _ in p.full] == [0, 2]
    p = plan_query([0, 1], 2, {1, 2}, HYB, RT, {}, RNG)
    req = p.requests()
    assert {"shard": 0, "piece": True} in req[1] and {"shard": 0, "piece": True} in req[2]


def test_merge_dedups_and_sorts():
    ids, scores = merge_topk([([5, 3], [0.9, 0.5]), ([5, 7, -1], [0.9, 0.8, 0.0])], 3)
    assert ids == [5, 7, 3] and scores == [0.9, 0.8, 0.5]


# ------------------------------------------------------------------ round trip through node apps

HNSW = {"M": 8, "ef_construction": 40, "ef_search": 64}
N, S = 3, 4


def _layout(out, hybrid: bool):
    rng = np.random.default_rng(0)
    v = rng.normal(size=(400, 8)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    cents = rng.normal(size=(S, 8)).astype(np.float32)
    cents /= np.linalg.norm(cents, axis=1, keepdims=True)
    sh = Shards("semantic", np.argmax(v @ cents.T, axis=1), cents)
    if hybrid:
        pl, stripe = place_hybrid(sh.assign, np.full(S, 2), sh.sizes, N)
    else:
        pl, stripe = place(np.full(S, 2), sh.sizes, N), None
    pieces = build_files(out, v, sh, pl.nodes, stripe, HNSW)
    shards = [{"id": s, "size": int(sh.sizes[s]), "file": f"shards/s{s:03d}.faiss", "copies": pl.nodes[s],
               "pieces": pieces.get(s, [])} for s in range(S)]
    nodes = [{"id": n, "shards": [s["id"] for s in shards if n in s["copies"]],
              "pieces": [{"shard": s["id"], "file": p["file"]} for s in shards for p in s["pieces"] if p["node"] == n]}
             for n in range(N)]
    np.save(out / "centroids.npy", cents)
    (out / "manifest.json").write_text(json.dumps({
        "name": out.name, "nodes_count": N, "dim": 8, "hnsw": HNSW, "routing": "centroids", "fanout_m": 2,
        "shards": shards, "nodes": nodes}))
    return v, sh


def _dead_transport():
    def handler(request):
        raise httpx.ConnectError("node is dead", request=request)
    return httpx.MockTransport(handler)


async def _round_trip(out, kill: int | None):
    apps = [create_app(out, n) for n in range(N)]
    clients = [httpx.AsyncClient(transport=httpx.ASGITransport(app=a), base_url=f"http://node{n}")
               for n, a in enumerate(apps)]
    router = Router(out, [f"http://node{n}" for n in range(N)], Runtime(heartbeat_s=0.05), clients=clients)
    await router.start(wait_s=5)
    try:
        if kill is not None:  # the node dies; the heartbeat has not noticed yet
            clients[kill]._transport = _dead_transport()
        return [await router.query(q, k=5) for q in QUERIES], router
    finally:
        await router.close()
        await asyncio.gather(*(c.aclose() for c in clients))


QUERIES: list = []


@pytest.mark.parametrize("hybrid", [False, True])
def test_round_trip_healthy_returns_exact_self_match(tmp_path, hybrid):
    v, _ = _layout(tmp_path, hybrid)
    QUERIES[:] = [v[i] for i in range(5)]
    results, _ = asyncio.run(_round_trip(tmp_path, kill=None))
    assert all(r["ids"][0] == i for i, r in enumerate(results))  # each vector finds itself first
    assert all(not r["node_failures"] for r in results)


def test_round_trip_node_dies_mid_query_hybrid_still_answers(tmp_path):
    v, sh = _layout(tmp_path, hybrid=True)
    man = json.loads((tmp_path / "manifest.json").read_text())
    victim = 0
    homed = [s["id"] for s in man["shards"] if s["copies"][0] == victim]
    assert homed, "toy layout should give node 0 at least one primary"
    members = [int(np.flatnonzero(sh.assign == s)[0]) for s in homed]
    QUERIES[:] = [v[i] for i in members]
    results, router = asyncio.run(_round_trip(tmp_path, kill=victim))
    first = results[0]
    assert first["retried"] and victim in first["node_failures"]  # failed, re-planned without it
    later = results[-1] if len(results) > 1 else first
    assert victim in router.suspect
    # Vectors whose primary died are still found, from backup pieces on the live nodes.
    assert all(r["ids"][0] == i for r, i in zip(results, members))
    assert later["shards_degraded"] >= 1
