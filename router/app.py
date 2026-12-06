"""Router as an HTTP service (thin wrapper around router.core.Router).

    LAYOUT_DIR=data/full/configs/hybrid_N4 \
    ENDPOINTS=experiments/generated/hybrid_N4.endpoints.json \
    uv run uvicorn --factory router.app:from_env --port 8000

Environment
    LAYOUT_DIR      layout folder (manifest.json, centroids.npy)
    ENDPOINTS       endpoints.json written by experiments/cluster.py
    ENDPOINT_KIND   "host" (router on the host, default) or "network" (router inside the compose network)
    RUNTIME         optional YAML/JSON file with a `runtime:` block (feature flags)

Endpoints
    POST /query   {"vector": [...], "k": 10, "m": null} -> merged top-k + routing diagnostics
    GET  /cluster node states (heartbeat view, suspects, in-flight requests, up/down events)
    GET  /health
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import yaml
from fastapi import FastAPI
from pydantic import BaseModel

from router.core import Router, Runtime


class QueryRequest(BaseModel):
    vector: list[float]
    k: int = 10
    m: int | None = None


def create_app(layout_dir: str, urls: list[str], runtime: Runtime) -> FastAPI:
    router = Router(layout_dir, urls, runtime)

    @asynccontextmanager
    async def lifespan(_app):
        await router.start()
        yield
        await router.close()

    app = FastAPI(title="router", lifespan=lifespan)

    @app.post("/query")
    async def query(req: QueryRequest) -> dict:
        return await router.query(req.vector, req.k, req.m)

    @app.get("/cluster")
    def cluster() -> dict:
        return router.state()

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "layout": router.man["name"], "alive": sorted(router.alive())}

    return app


def from_env() -> FastAPI:
    eps = json.loads(Path(os.environ["ENDPOINTS"]).read_text(encoding="utf-8"))
    rt = {}
    if os.environ.get("RUNTIME"):
        rt = yaml.safe_load(Path(os.environ["RUNTIME"]).read_text(encoding="utf-8")).get("runtime", {})
    return create_app(os.environ["LAYOUT_DIR"], eps[os.environ.get("ENDPOINT_KIND", "host")], Runtime.from_dict(rt))
