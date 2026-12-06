"""Shard node service.

One node = one Docker container. On startup it reads the layout's manifest.json and loads the indexes
assigned to its NODE_ID: full copies of shards (primaries and replicas) and striped backup pieces.

Endpoints
    GET  /health   cheap liveness probe for the router's heartbeat failure detector
    POST /search   search several shards/pieces held here in ONE request, return the merged top-k per query
    POST /load     load an index (from a layout file, or from raw vectors+ids sent by a peer) - self-healing
    GET  /export   ?shard=&piece=&ids_only=  ids + vectors of one held index, binary .npz (healing source)
    POST /load_raw ?shard=&piece=  build an index from a binary .npz body (healing target); replaces any old one
    POST /drop     unload an index (rebalancing after healing)
    GET  /stats    requests and vectors searched, per shard and piece (load-imbalance measurements)

Run locally (no Docker):
    NODE_ID=0 LAYOUT_DIR=data/sub2000/configs/hybrid_N4 uv run uvicorn --factory node.app:from_env --port 8100
Environment
    NODE_ID       this node's id in the manifest (required)
    LAYOUT_DIR    folder with manifest.json, shards/, pieces/ (required)
    EF_SEARCH     override the manifest's HNSW efSearch (optional)
    FAISS_THREADS OpenMP threads per search (default 1: concurrency comes from parallel requests)
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from prep import indexes, transfer

# --------------------------------------------------------------------------------------------- API models


class Target(BaseModel):
    shard: int
    piece: bool = False  # True = this node's backup piece of the shard (degraded-shard path)


class SearchRequest(BaseModel):
    vectors: list[list[float]] = Field(..., description="query vectors, unit-normalised")
    k: int = 10
    targets: list[Target]
    # No per-request efSearch: changing it mutates an index other threads may be searching.
    # It is a controlled variable anyway; set it per container with EF_SEARCH.


class Hits(BaseModel):
    ids: list[int]
    scores: list[float]


class SearchResponse(BaseModel):
    node: int
    results: list[Hits]  # one per query: merged top-k over all targets found here
    searched: list[Target]
    missing: list[Target]  # requested but not held here (router treats as a routing error)
    took_ms: float


class LoadRequest(BaseModel):
    shard: int
    piece: bool = False
    file: str | None = None  # path relative to LAYOUT_DIR, e.g. "shards/s003.faiss"
    ids: list[int] | None = None  # or raw data sent by a peer during healing
    vectors: list[list[float]] | None = None


class DropRequest(BaseModel):
    shard: int
    piece: bool = False


# --------------------------------------------------------------------------------------------- node state


class Node:
    """The indexes this node holds, keyed by (shard, is_piece)."""

    def __init__(self, layout_dir: Path, node_id: int, ef_search: int | None = None):
        self.dir = Path(layout_dir)
        self.id = node_id
        self.manifest = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        if not 0 <= node_id < self.manifest["nodes_count"]:
            raise ValueError(f"NODE_ID {node_id} not in manifest ({self.manifest['nodes_count']} nodes)")
        self.hnsw = self.manifest["hnsw"]
        self.ef = ef_search or self.hnsw["ef_search"]
        self.dim = self.manifest["dim"]
        self.index: dict[tuple[int, bool], object] = {}
        self.lock = threading.Lock()  # guards self.index changes and counters
        self.requests: Counter = Counter()
        self.vectors_searched: Counter = Counter()
        self.started = time.time()

        spec = self.manifest["nodes"][node_id]
        files = {s["id"]: s["file"] for s in self.manifest["shards"]}
        for s in spec["shards"]:
            self.index[(s, False)] = indexes.load(self.dir / files[s], self.ef)
        for p in spec["pieces"]:
            self.index[(p["shard"], True)] = indexes.load(self.dir / p["file"], self.ef)

    def held(self) -> dict:
        with self.lock:
            keys = list(self.index)
        return {"shards": sorted(s for s, p in keys if not p), "pieces": sorted(s for s, p in keys if p)}

    def search(self, req: SearchRequest) -> SearchResponse:
        t0 = time.perf_counter()
        q = np.asarray(req.vectors, dtype=np.float32)
        if q.ndim != 2 or q.shape[1] != self.dim:
            raise HTTPException(422, f"vectors must be (n, {self.dim})")
        with self.lock:
            found = [(t, self.index.get((t.shard, t.piece))) for t in req.targets]
        searched = [t for t, idx in found if idx is not None]
        missing = [t for t, idx in found if idx is None]

        per_s: list[list[np.ndarray]] = [[] for _ in range(len(q))]
        per_i: list[list[np.ndarray]] = [[] for _ in range(len(q))]
        for t, idx in found:
            if idx is None:
                continue
            D, I = indexes.search(idx, q, req.k)
            for j in range(len(q)):
                per_s[j].append(D[j])
                per_i[j].append(I[j])
            with self.lock:
                key = f"{'p' if t.piece else 's'}{t.shard}"
                self.requests[key] += len(q)
                self.vectors_searched[key] += len(q) * idx.ntotal

        results = []
        for j in range(len(q)):
            if per_i[j]:
                s, i = indexes.merge_topk(per_s[j], per_i[j], req.k)
                results.append(Hits(ids=i.tolist(), scores=s.tolist()))
            else:
                results.append(Hits(ids=[], scores=[]))
        return SearchResponse(node=self.id, results=results, searched=searched, missing=missing,
                              took_ms=(time.perf_counter() - t0) * 1000)

    def load(self, req: LoadRequest) -> dict:
        if req.file:
            path = (self.dir / req.file).resolve()
            if self.dir.resolve() not in path.parents:
                raise HTTPException(400, "file must be inside the layout directory")
            idx = indexes.load(path, self.ef)
        elif req.ids is not None and req.vectors is not None:
            v = np.asarray(req.vectors, dtype=np.float32)
            if v.shape != (len(req.ids), self.dim):
                raise HTTPException(422, f"vectors must be (len(ids), {self.dim})")
            idx = indexes.build(v, np.asarray(req.ids, np.int64), self.hnsw["M"], self.hnsw["ef_construction"], self.ef)
        else:
            raise HTTPException(422, "give either file, or ids + vectors")
        with self.lock:
            self.index[(req.shard, req.piece)] = idx
        return {"node": self.id, "loaded": {"shard": req.shard, "piece": req.piece}, "size": int(idx.ntotal)}

    def export(self, shard: int, piece: bool, ids_only: bool = False) -> bytes:
        with self.lock:
            idx = self.index.get((shard, piece))
        if idx is None:
            raise HTTPException(404, f"{'piece' if piece else 'shard'} {shard} not held here")
        ids, vecs = indexes.export_vectors(idx)
        if ids_only:  # coverage checks during healing need only the ids (8 bytes vs ~1.5 KB per vector)
            vecs = np.zeros((len(ids), 0), np.float32)
        with self.lock:
            self.requests[f"export_{'p' if piece else 's'}{shard}"] += 1
        return transfer.pack(ids, vecs)

    def load_raw(self, shard: int, piece: bool, body: bytes) -> dict:
        ids, vecs = transfer.unpack(body)
        if vecs.ndim != 2 or vecs.shape != (len(ids), self.dim):
            raise HTTPException(422, f"vectors must be (len(ids), {self.dim})")
        idx = indexes.build(vecs, ids, self.hnsw["M"], self.hnsw["ef_construction"], self.ef)
        with self.lock:
            self.index[(shard, piece)] = idx
        return {"node": self.id, "loaded": {"shard": shard, "piece": piece}, "size": int(idx.ntotal)}

    def drop(self, req: DropRequest) -> dict:
        with self.lock:
            gone = self.index.pop((req.shard, req.piece), None)
        return {"node": self.id, "dropped": gone is not None}

    def stats(self) -> dict:
        with self.lock:
            return {"node": self.id, "requests": dict(self.requests), "vectors_searched": dict(self.vectors_searched),
                    "total_requests": sum(self.requests.values()),
                    "total_vectors_searched": sum(self.vectors_searched.values())}


# --------------------------------------------------------------------------------------------- app


def create_app(layout_dir: str | Path, node_id: int, ef_search: int | None = None, threads: int = 1) -> FastAPI:
    indexes.set_threads(threads)
    node = Node(Path(layout_dir), node_id, ef_search)
    app = FastAPI(title=f"shard node {node_id}")
    app.state.node = node

    @app.get("/health")
    def health() -> dict:
        h = node.held()
        return {"node": node.id, "status": "ok", "layout": node.manifest["name"],
                "shards": len(h["shards"]), "pieces": len(h["pieces"]), "uptime_s": time.time() - node.started}

    @app.get("/held")
    def held() -> dict:
        return {"node": node.id, **node.held()}

    # Plain `def` (not async): FastAPI runs these in a thread pool, and FAISS releases the GIL while
    # searching, so concurrent requests use the container's cores.
    @app.post("/search", response_model=SearchResponse)
    def search(req: SearchRequest) -> SearchResponse:
        return node.search(req)

    @app.post("/load")
    def load(req: LoadRequest) -> dict:
        return node.load(req)

    @app.get("/export")
    def export(shard: int, piece: bool = False, ids_only: bool = False) -> Response:
        return Response(content=node.export(shard, piece, ids_only), media_type="application/octet-stream")

    @app.post("/load_raw")
    async def load_raw(request: Request, shard: int, piece: bool = False) -> dict:
        body = await request.body()
        return await run_in_threadpool(node.load_raw, shard, piece, body)  # HNSW build off the event loop

    @app.post("/drop")
    def drop(req: DropRequest) -> dict:
        return node.drop(req)

    @app.get("/stats")
    def stats() -> dict:
        return node.stats()

    return app


def from_env() -> FastAPI:
    """uvicorn --factory entry point; configuration comes from the container environment."""
    try:
        node_id = int(os.environ["NODE_ID"])
        layout_dir = os.environ["LAYOUT_DIR"]
    except KeyError as e:
        raise SystemExit(f"missing environment variable {e}") from None
    ef = os.environ.get("EF_SEARCH")
    return create_app(layout_dir, node_id, int(ef) if ef else None, int(os.environ.get("FAISS_THREADS", "1")))
