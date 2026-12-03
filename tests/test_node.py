"""Shard node service on a toy hybrid layout: loads only its own indexes, searches shards and pieces,
reports missing targets, and loads/drops indexes for healing."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from node.app import create_app
from prep.export import build_files
from prep.placement import place_hybrid
from prep.sharding import Shards

HNSW = {"M": 8, "ef_construction": 40, "ef_search": 64}
N = 3


@pytest.fixture(scope="module")
def layout(tmp_path_factory):
    out = tmp_path_factory.mktemp("hybrid")
    rng = np.random.default_rng(0)
    v = rng.normal(size=(400, 8)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    sh = Shards("semantic", rng.integers(0, 4, len(v)), None)
    pl, stripe = place_hybrid(sh.assign, np.full(4, 2), sh.sizes, N)
    pieces = build_files(out, v, sh, pl.nodes, stripe, HNSW)
    shards = [{"id": s, "size": int(sh.sizes[s]), "file": f"shards/s{s:03d}.faiss", "copies": pl.nodes[s],
               "pieces": pieces[s]} for s in range(4)]
    nodes = [{"id": n, "shards": [s["id"] for s in shards if n in s["copies"]],
              "pieces": [{"shard": s["id"], "file": p["file"]} for s in shards for p in s["pieces"] if p["node"] == n]}
             for n in range(N)]
    (out / "manifest.json").write_text(json.dumps(
        {"name": "toy", "nodes_count": N, "dim": 8, "hnsw": HNSW, "shards": shards, "nodes": nodes}))
    return out, v, sh, shards, nodes


def client(layout, node_id):
    return TestClient(create_app(layout[0], node_id))


def test_health_and_holdings(layout):
    _, _, _, _, nodes = layout
    for n in range(N):
        h = client(layout, n).get("/held").json()
        assert h["shards"] == sorted(nodes[n]["shards"])
        assert h["pieces"] == sorted(p["shard"] for p in nodes[n]["pieces"])
        assert client(layout, n).get("/health").json()["status"] == "ok"


def test_search_own_shard_finds_itself(layout):
    _, v, sh, shards, nodes = layout
    s = nodes[0]["shards"][0]
    member = int(np.flatnonzero(sh.assign == s)[0])
    r = client(layout, 0).post("/search", json={"vectors": [v[member].tolist()], "k": 5,
                                                "targets": [{"shard": s}]}).json()
    assert r["results"][0]["ids"][0] == member
    assert r["missing"] == []


def test_pieces_cover_a_lost_primary(layout):
    """Searching a shard's pieces on all non-home nodes returns the same vector as the full shard."""
    _, v, sh, shards, _ = layout
    s = shards[0]
    member = int(np.flatnonzero(sh.assign == s["id"])[0])
    found = []
    for p in s["pieces"]:
        r = client(layout, p["node"]).post("/search", json={
            "vectors": [v[member].tolist()], "k": 3, "targets": [{"shard": s["id"], "piece": True}]}).json()
        found += r["results"][0]["ids"]
    assert member in found


def test_missing_target_reported(layout):
    _, v, _, shards, nodes = layout
    not_here = next(s["id"] for s in shards if 0 not in s["copies"])
    r = client(layout, 0).post("/search", json={"vectors": [v[0].tolist()], "k": 3,
                                                "targets": [{"shard": not_here}]}).json()
    assert r["missing"] == [{"shard": not_here, "piece": False}] and r["results"][0]["ids"] == []


def test_load_from_vectors_then_drop(layout):
    _, v, sh, shards, _ = layout
    c = client(layout, 0)
    s = next(x["id"] for x in shards if 0 not in x["copies"])
    ids = np.flatnonzero(sh.assign == s)
    assert c.post("/load", json={"shard": s, "ids": ids.tolist(), "vectors": v[ids].tolist()}).json()["size"] == len(ids)
    r = c.post("/search", json={"vectors": [v[ids[0]].tolist()], "k": 1, "targets": [{"shard": s}]}).json()
    assert r["results"][0]["ids"] == [int(ids[0])]
    assert c.post("/drop", json={"shard": s}).json()["dropped"] is True
    assert c.post("/load", json={"shard": s, "file": "../../etc/passwd"}).status_code == 400


def test_bad_dimension_rejected(layout):
    r = client(layout, 0).post("/search", json={"vectors": [[0.1, 0.2]], "k": 1, "targets": [{"shard": 0}]})
    assert r.status_code == 422


def test_stats_count_requests(layout):
    _, v, _, _, nodes = layout
    c = client(layout, 1)
    s = nodes[1]["shards"][0]
    c.post("/search", json={"vectors": [v[0].tolist(), v[1].tolist()], "k": 2, "targets": [{"shard": s}]})
    st = c.get("/stats").json()
    assert st["requests"][f"s{s}"] == 2 and st["total_vectors_searched"] > 0
