"""Self-healing, hedging and node data transfer, on in-process toy clusters."""

import asyncio
import json

import numpy as np
from fastapi.testclient import TestClient
from toy import SlowTransport, dead_transport, make_layout, node_clients

from controller.healer import HealConfig, Healer
from node.app import create_app
from prep import transfer
from router.core import Router, Runtime


def test_node_export_then_load_raw_elsewhere(tmp_path):
    v, sh = make_layout(tmp_path, hybrid=False)
    man = json.loads((tmp_path / "manifest.json").read_text())
    s = man["shards"][0]
    src, dst = s["copies"][0], next(n for n in range(3) if n not in s["copies"])
    blob = TestClient(create_app(tmp_path, src)).get("/export", params={"shard": 0, "piece": "false"}).content
    ids, vecs = transfer.unpack(blob)
    assert sorted(ids.tolist()) == np.flatnonzero(sh.assign == 0).tolist() and vecs.shape == (len(ids), 8)
    c = TestClient(create_app(tmp_path, dst))
    assert c.post("/load_raw", params={"shard": 0, "piece": "false"}, content=blob).json()["size"] == len(ids)
    r = c.post("/search", json={"vectors": [v[ids[0]].tolist()], "k": 1, "targets": [{"shard": 0}]}).json()
    assert r["results"][0]["ids"] == [int(ids[0])]
    assert TestClient(create_app(tmp_path, dst)).get("/export", params={"shard": 0}).status_code == 404
    slim = TestClient(create_app(tmp_path, src)).get("/export", params={"shard": 0, "ids_only": "true"}).content
    ids2, vecs2 = transfer.unpack(slim)
    # Toy vectors are 8-d; with real 384-d vectors the saving is ~190x per vector instead of ~2.7x here.
    assert np.array_equal(ids2, ids) and vecs2.shape == (len(ids), 0) and len(slim) < len(blob) / 2


async def _heal(out, sh, hybrid: bool, dead: int):
    clients = node_clients(out, 3)
    router = Router(out, [f"http://node{i}" for i in range(3)], Runtime(heartbeat_s=0.05), clients=clients)
    await router.start(wait_s=5)
    try:
        clients[dead]._transport = dead_transport()
        await asyncio.sleep(0.4)  # heartbeat marks it down
        assert not router.up[dead]
        summary = await Healer(router, HealConfig(down_for_s=0)).heal_node(dead)
        held = {i: (await clients[i].get("/held")).json() for i in range(3) if i != dead}
        return summary, router, held
    finally:
        await router.close()
        await asyncio.gather(*(c.aclose() for c in clients))


def test_hybrid_rebuilds_lost_primaries_from_pieces_and_restores_backups(tmp_path):
    v, sh = make_layout(tmp_path, hybrid=True)
    man = json.loads((tmp_path / "manifest.json").read_text())
    dead = 0
    homed = [s["id"] for s in man["shards"] if s["copies"][0] == dead]
    summary, router, held = asyncio.run(_heal(tmp_path, sh, True, dead))
    assert summary["rebuilt"] == len(homed) and summary["lost"] == 0 and summary["errors"] == 0
    for s, info in enumerate(router.shards):
        assert dead not in info.copies and dead not in info.piece_nodes
        home = info.copies[0]
        assert s in held[home]["shards"]  # the new primary is really loaded there
        assert home not in info.piece_nodes  # a shard's backup never shares a node with its full copy
    assert summary["mb"] > 0


def test_replica_layout_copies_lost_replicas(tmp_path):
    v, sh = make_layout(tmp_path, hybrid=False)
    summary, router, held = asyncio.run(_heal(tmp_path, sh, False, dead=1))
    assert summary["lost"] == 0 and summary["errors"] == 0
    for s, info in enumerate(router.shards):
        assert 1 not in info.copies and len(info.copies) == 2  # back to two live copies
        assert all(s in held[n]["shards"] for n in info.copies)


def test_queries_after_healing_need_no_degraded_path(tmp_path):
    v, sh = make_layout(tmp_path, hybrid=True)

    async def go():
        clients = node_clients(tmp_path, 3)
        router = Router(tmp_path, [f"http://node{i}" for i in range(3)], Runtime(heartbeat_s=0.05), clients=clients)
        await router.start(wait_s=5)
        try:
            clients[0]._transport = dead_transport()
            await asyncio.sleep(0.4)
            before = await router.query(v[0], k=3)
            await Healer(router, HealConfig(down_for_s=0)).heal_node(0)
            after = [await router.query(v[i], k=3) for i in range(20)]
            return before, after
        finally:
            await router.close()
            await asyncio.gather(*(c.aclose() for c in clients))

    before, after = asyncio.run(go())
    assert all(r["shards_degraded"] == 0 for r in after)
    assert all(r["ids"][0] == i for i, r in enumerate(after))  # nothing lost: one dead node, all pieces alive


def test_hedging_beats_a_straggler(tmp_path):
    v, sh = make_layout(tmp_path, hybrid=False)  # two full copies per shard, so requests can be hedged

    async def go():
        clients = node_clients(tmp_path, 3)
        rt = Runtime(heartbeat_s=0.5, hedge=True, hedge_min_ms=5)
        router = Router(tmp_path, [f"http://node{i}" for i in range(3)], rt, clients=clients)
        await router.start(wait_s=5)
        try:
            for i in range(60):  # history for the p95 threshold
                await router.query(v[i], k=3)
            clients[2]._transport = SlowTransport(clients[2]._transport, delay_s=0.5)
            out = [await router.query(v[i], k=3) for i in range(30)]
            return out
        finally:
            await router.close()
            await asyncio.gather(*(c.aclose() for c in clients))

    out = asyncio.run(go())
    hit_slow = [r for r in out if r["hedged"]]
    assert hit_slow, "queries routed to the slow node should be hedged"
    assert max(r["latency_ms"] for r in hit_slow) < 400  # answered by the other copy, not after 500 ms
    assert all(r["ids"][0] == i for i, r in enumerate(out))
