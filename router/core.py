"""Router core (asyncio). Used directly by experiment runners and wrapped as a service by router/app.py.

For one query vector:
  1. ROUTE   rank shards by centroid similarity (semantic) or take all shards in id order (hash).
  2. PLAN    walk the ranking until m shards are covered:
               - shard has a live full copy  -> search it on one node (power-of-two-choices between copies)
               - no live full copy, but live backup pieces (hybrid) -> DEGRADED: search its pieces on every
                 live node. If some pieces are lost too (shard partial) and it is one of the normal m, widen
                 the fan-out by one so the next-closest shard is searched too (no cascade: at most 2m shards,
                 the rule sim Q3 evaluated). With every piece alive the shard is complete: nothing is added.
               - nothing live -> LOST; with `fallback` the next-closest shard takes its slot
  3. SEND    one HTTP request per node, listing every shard/piece wanted there, all nodes in parallel.
  4. HEDGE   (optional) if a node request is slower than the recent p95, send the same targets to other
             live full copies and keep whichever answer arrives first; the loser is cancelled. Only when
             every target of that request has another full copy (backup pieces are never hedged).
  5. RETRY   if a node fails mid-query (died before the heartbeat noticed), mark it suspect, re-plan
             without it, and send only what is still missing. One retry round.
  6. MERGE   global top-k by score, duplicates (from replicas) removed.

Failure detection: every `heartbeat_s` the router GETs /health on each node; `misses` consecutive failures
mark a node DOWN, one success marks it UP again. Transitions are recorded as events (detection time).

Self-healing lives in controller/healer.py: it watches this router's failure detector and rebuilds lost
data on surviving nodes, then updates the shard map the router plans with.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import numpy as np

NOT_IMPLEMENTED: tuple[str, ...] = ()  # every runtime flag is implemented


@dataclass
class Runtime:
    """Router feature flags (the `runtime` block of an experiment config). Identical across strategies."""
    p2c: bool = True
    retry: bool = True
    hedge: bool = False
    fallback: bool = True
    degraded_path: bool = True
    self_healing: bool = False
    heartbeat_s: float = 0.5
    misses: int = 3
    request_timeout_s: float = 2.0
    hedge_quantile: float = 0.95  # hedge a node request slower than this quantile of recent requests
    hedge_min_ms: float = 2.0  # never hedge below this delay
    hedge_window: int = 1000  # recent node requests used for the quantile

    @classmethod
    def from_dict(cls, d: dict | None) -> "Runtime":
        d = dict(d or {})
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown runtime flags: {sorted(unknown)}")
        return cls(**d)


@dataclass
class ShardInfo:
    copies: list[int]  # nodes holding a full copy; first = primary
    piece_nodes: list[int]  # nodes holding a backup piece (hybrid); never the primary's node


@dataclass
class Plan:
    full: list[tuple[int, int]] = field(default_factory=list)  # (shard, node)
    degraded: list[tuple[int, list[int]]] = field(default_factory=list)  # (shard, live piece nodes)
    lost: list[int] = field(default_factory=list)

    def requests(self) -> dict[int, list[dict]]:
        """node -> targets for its /search request."""
        req: dict[int, list[dict]] = {}
        for s, n in self.full:
            req.setdefault(n, []).append({"shard": s, "piece": False})
        for s, nodes in self.degraded:
            for n in nodes:
                req.setdefault(n, []).append({"shard": s, "piece": True})
        return req


def plan_query(order: list[int], m: int, alive: set[int], shards: list[ShardInfo], rt: Runtime,
               inflight: dict[int, int], rng: random.Random, skip: set[int] = frozenset()) -> Plan:
    """Pure planning step (unit-tested). `skip` = shards already answered (used by the retry round)."""
    p = Plan()
    slots, used = m, 0
    for s in order:
        if used >= slots:
            break
        info = shards[s]
        in_base = used < m  # one of the query's normal m shards (not an extra added for a degraded one)
        live = [n for n in info.copies if n in alive]
        if live:
            used += 1
            if s not in skip:
                p.full.append((s, _choose(live, rt.p2c, inflight, rng)))
            continue
        live_pieces = [n for n in info.piece_nodes if n in alive]
        if rt.degraded_path and live_pieces:
            used += 1
            # A partial shard (some pieces sit on dead nodes too) also gets the next-closest shard searched.
            # Only for shards among the normal m (no cascade): the failure path searches at most 2m shards,
            # as in sim Q3. With every piece alive the shard is complete, so nothing is added.
            if in_base and len(live_pieces) < len(info.piece_nodes):
                slots += 1
            if s not in skip:
                p.degraded.append((s, live_pieces))
            continue
        p.lost.append(s)
        if not rt.fallback:
            used += 1  # without fallback a lost shard still uses up its slot
    return p


def _choose(live: list[int], p2c: bool, inflight: dict[int, int], rng: random.Random) -> int:
    """Power of two choices: sample two live copies, take the one with fewer requests in flight."""
    if not p2c or len(live) == 1:
        return live[0]
    a, b = rng.sample(live, 2)
    return a if inflight.get(a, 0) <= inflight.get(b, 0) else b


def merge_topk(hits: list[tuple[list[int], list[float]]], k: int) -> tuple[list[int], list[float]]:
    best: dict[int, float] = {}
    for ids, scores in hits:
        for i, s in zip(ids, scores):
            if i >= 0 and s > best.get(i, -np.inf):
                best[i] = s
    top = sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
    return [i for i, _ in top], [s for _, s in top]


class Router:
    def __init__(self, layout_dir: str | Path, urls: list[str], runtime: Runtime | None = None,
                 clients: list[httpx.AsyncClient] | None = None, seed: int = 0):
        self.dir = Path(layout_dir)
        self.man = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        self.N = self.man["nodes_count"]
        if len(urls) != self.N:
            raise ValueError(f"{len(urls)} node URLs for a {self.N}-node layout")
        self.rt = runtime or Runtime()
        self.shards = [ShardInfo(s["copies"], [p["node"] for p in s["pieces"]]) for s in self.man["shards"]]
        self.S = len(self.shards)
        self.m = self.man["fanout_m"]
        self.centroids = np.load(self.dir / "centroids.npy") if self.man["routing"] == "centroids" else None
        self.urls = urls
        self._own_clients = clients is None
        limits = httpx.Limits(max_connections=64, max_keepalive_connections=64)
        self.clients = clients or [httpx.AsyncClient(base_url=u, timeout=self.rt.request_timeout_s, limits=limits)
                                   for u in urls]
        self.up = [True] * self.N  # heartbeat view
        self.suspect: set[int] = set()  # failed a request; cleared by the next successful heartbeat
        self.miss = [0] * self.N
        self.inflight = {n: 0 for n in range(self.N)}
        self.events: list[dict] = []
        self.latencies: deque = deque(maxlen=self.rt.hedge_window)  # recent successful node requests, ms
        self.rng = random.Random(seed)
        self._hb: asyncio.Task | None = None

    # ------------------------------------------------------------------ lifecycle

    async def start(self, wait_s: float = 60.0) -> None:
        """Wait until every node answers /health, then start the heartbeat loop."""
        deadline = time.monotonic() + wait_s
        while True:
            ok = await asyncio.gather(*(self._probe(n) for n in range(self.N)))
            if all(ok):
                break
            if time.monotonic() > deadline:
                raise RuntimeError(f"nodes not healthy: {[n for n, o in enumerate(ok) if not o]}")
            await asyncio.sleep(0.5)
        self.up = [True] * self.N
        self.miss = [0] * self.N
        self._hb = asyncio.create_task(self._heartbeat_loop())

    async def close(self) -> None:
        if self._hb:
            self._hb.cancel()
            try:
                await self._hb
            except asyncio.CancelledError:
                pass
        if self._own_clients:
            await asyncio.gather(*(c.aclose() for c in self.clients))

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, *exc):
        await self.close()

    # ------------------------------------------------------------------ failure detection

    async def _probe(self, n: int) -> bool:
        try:
            r = await self.clients[n].get("/health", timeout=max(0.2, self.rt.heartbeat_s * 0.8))
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    async def _heartbeat_loop(self) -> None:
        while True:
            results = await asyncio.gather(*(self._probe(n) for n in range(self.N)))
            now = time.time()
            for n, ok in enumerate(results):
                if ok:
                    self.miss[n] = 0
                    self.suspect.discard(n)
                    if not self.up[n]:
                        self.up[n] = True
                        self.events.append({"t": now, "node": n, "event": "up"})
                else:
                    self.miss[n] += 1
                    if self.up[n] and self.miss[n] >= self.rt.misses:
                        self.up[n] = False
                        self.events.append({"t": now, "node": n, "event": "down"})
            await asyncio.sleep(self.rt.heartbeat_s)

    def alive(self) -> set[int]:
        return {n for n in range(self.N) if self.up[n] and n not in self.suspect}

    def state(self) -> dict:
        return {"up": self.up, "suspect": sorted(self.suspect), "inflight": self.inflight,
                "events": self.events[-50:], "runtime": self.rt.__dict__,
                "not_implemented": [f for f in NOT_IMPLEMENTED if getattr(self.rt, f)]}

    # ------------------------------------------------------------------ queries

    def route(self, vector: np.ndarray) -> list[int]:
        if self.centroids is None:
            return list(range(self.S))
        return np.argsort(-(self.centroids @ vector), kind="stable").tolist()

    async def _send(self, n: int, targets: list[dict], vector: list[float], k: int):
        self.inflight[n] += 1
        t = time.perf_counter()
        try:
            r = await self.clients[n].post("/search", json={"vectors": [vector], "k": k, "targets": targets})
            r.raise_for_status()
            body = r.json()
            ms = (time.perf_counter() - t) * 1000
            self.latencies.append(ms)
            return n, body, ms
        except httpx.HTTPError:
            self.suspect.add(n)
            return n, None, (time.perf_counter() - t) * 1000
        finally:
            self.inflight[n] -= 1

    def hedge_after_ms(self) -> float | None:
        """Delay after which a node request is hedged, or None (hedging off or not enough history yet)."""
        if not self.rt.hedge or len(self.latencies) < 50:
            return None
        return max(self.rt.hedge_min_ms, float(np.quantile(self.latencies, self.rt.hedge_quantile)))

    def _alternatives(self, n: int, targets: list[dict]) -> dict[int, list[dict]] | None:
        """Another live full copy for EVERY target of a request to node n, grouped by node; else None."""
        alive = self.alive()
        alt: dict[int, list[dict]] = {}
        for t in targets:
            if t["piece"]:
                return None
            live = [c for c in self.shards[t["shard"]].copies if c in alive and c != n]
            if not live:
                return None
            alt.setdefault(_choose(live, self.rt.p2c, self.inflight, self.rng), []).append(t)
        return alt

    async def _dispatch(self, n: int, targets: list[dict], vec: list[float], k: int):
        """Send one node request, hedging it if it is slow. Returns (results, hedged 0/1)."""
        after = self.hedge_after_ms()
        alt = self._alternatives(n, targets) if after is not None else None
        if not alt:
            return [await self._send(n, targets, vec, k)], 0
        first = asyncio.create_task(self._send(n, targets, vec, k))
        done, _ = await asyncio.wait({first}, timeout=after / 1000)
        if done:
            return [first.result()], 0
        async def send_backup():
            return await asyncio.gather(*(self._send(m, ts, vec, k) for m, ts in alt.items()))

        backup = asyncio.create_task(send_backup())
        pending = {first, backup}
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                res = [task.result()] if task is first else list(task.result())
                if all(body is not None for _, body, _ in res):
                    for p in pending:
                        p.cancel()
                    return res, 1
        return [first.result()] + list(backup.result()), 1  # both sides failed: let retry handle it

    async def query(self, vector, k: int = 10, m: int | None = None) -> dict:
        t0 = time.perf_counter()
        v = np.asarray(vector, dtype=np.float32)
        vec = v.tolist()
        order = self.route(v)
        m = self.S if self.centroids is None else (m or self.m)

        plan = plan_query(order, m, self.alive(), self.shards, self.rt, self.inflight, self.rng)
        plans = [plan]
        hits, answered, failed, node_ms, hedged = [], set(), [], {}, 0
        for rnd in range(2 if self.rt.retry else 1):
            sent = await asyncio.gather(*(self._dispatch(n, t, vec, k) for n, t in plan.requests().items()))
            out = [r for results, _ in sent for r in results]
            hedged += sum(h for _, h in sent)
            round_failed = []
            for n, body, ms in out:
                node_ms[n] = ms
                if body is None:
                    round_failed.append(n)
                    continue
                hits += [(h["ids"], h["scores"]) for h in body["results"]]
                answered |= {t["shard"] for t in body["searched"]}
            failed += round_failed
            if not round_failed or rnd == 1:
                break
            # Retry: re-plan without the failed nodes (now suspect), send only shards not yet answered.
            plan = plan_query(order, m, self.alive(), self.shards, self.rt, self.inflight, self.rng, skip=answered)
            plans.append(plan)

        ids, scores = merge_topk(hits, k)
        return {
            "ids": ids, "scores": scores, "latency_ms": (time.perf_counter() - t0) * 1000,
            "shards_full": sum(len(p.full) for p in plans), "shards_degraded": sum(len(p.degraded) for p in plans),
            "shards_lost": len(plans[-1].lost), "shards_answered": len(answered),
            "nodes_contacted": len(node_ms), "node_failures": failed, "retried": len(plans) > 1, "node_ms": node_ms,
            "hedged": hedged,
        }
