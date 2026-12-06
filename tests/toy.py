"""Shared test helper: a tiny exported layout (indexes + manifest) and in-process node clusters."""

import json

import httpx
import numpy as np

from node.app import create_app
from prep.export import build_files
from prep.placement import place, place_hybrid
from prep.sharding import Shards

HNSW = {"M": 8, "ef_construction": 40, "ef_search": 64}


def make_layout(out, hybrid: bool, n_nodes: int = 3, S: int = 4, r: int = 2, n: int = 400, seed: int = 0):
    """Write a toy layout into `out`. Returns (vectors, shards). Shards are centroid-routed (fan-out 2)."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 8)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    cents = rng.normal(size=(S, 8)).astype(np.float32)
    cents /= np.linalg.norm(cents, axis=1, keepdims=True)
    sh = Shards("semantic", np.argmax(v @ cents.T, axis=1), cents)
    if hybrid:
        pl, stripe = place_hybrid(sh.assign, np.full(S, r), sh.sizes, n_nodes)
    else:
        pl, stripe = place(np.full(S, r), sh.sizes, n_nodes), None
    pieces = build_files(out, v, sh, pl.nodes, stripe, HNSW)
    shards = [{"id": s, "size": int(sh.sizes[s]), "file": f"shards/s{s:03d}.faiss", "copies": pl.nodes[s],
               "pieces": pieces.get(s, []), "w": 1.0 / S, "u": 0.5} for s in range(S)]
    nodes = [{"id": i, "shards": [s["id"] for s in shards if i in s["copies"]],
              "pieces": [{"shard": s["id"], "file": p["file"]} for s in shards for p in s["pieces"] if p["node"] == i]}
             for i in range(n_nodes)]
    np.save(out / "centroids.npy", cents)
    (out / "manifest.json").write_text(json.dumps({
        "name": out.name, "nodes_count": n_nodes, "dim": 8, "hnsw": HNSW, "routing": "centroids", "fanout_m": 2,
        "shards": shards, "nodes": nodes}))
    return v, sh


def node_clients(out, n_nodes: int) -> list[httpx.AsyncClient]:
    """One in-process node app per node, reachable through an ASGI transport (no sockets)."""
    return [httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(out, i)), base_url=f"http://node{i}")
            for i in range(n_nodes)]


def dead_transport() -> httpx.MockTransport:
    def handler(request):
        raise httpx.ConnectError("node is dead", request=request)
    return httpx.MockTransport(handler)


class SlowTransport(httpx.AsyncBaseTransport):
    """Delays /search requests to a node (a straggler), passing everything else through."""

    def __init__(self, inner: httpx.AsyncBaseTransport, delay_s: float):
        self.inner, self.delay_s = inner, delay_s

    async def handle_async_request(self, request):
        import asyncio

        if request.url.path == "/search":
            await asyncio.sleep(self.delay_s)
        return await self.inner.handle_async_request(request)
