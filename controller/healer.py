"""Self-healing: when a node has been down for `down_for_s`, rebuild what it held on surviving nodes.

It watches the router's failure detector and edits the router's shard map once each rebuild is loaded, so
queries switch from the degraded path back to a full copy without restarting anything.

For every shard the dead node held a FULL copy of (most valuable shards first, by measured w*u):
    source = a live full copy (replica layouts: hash, semantic) -> copy it from ONE node
           = otherwise its backup pieces (hybrid)               -> fetch the pieces from ALL live nodes
             in parallel and merge them (pieces on other dead nodes are lost for good: reported)
    target = the least-loaded live node without a full copy of the shard
    then   = if the target held a backup piece of that shard, move that piece to another node, so a
             shard's backup never shares a node with its full copy
For every shard the dead node held a backup PIECE of (hybrid):
    rebuild the missing piece from a live full copy (full copy minus what the live pieces cover) and add it
    to another live node's piece, restoring full backup coverage.

All data moves over HTTP between nodes (GET /export -> POST /load_raw), so every layout pays for its own
transfers and index builds; nothing is reloaded from the shared layout files.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

import numpy as np

from prep import transfer


@dataclass
class HealConfig:
    down_for_s: float = 5.0  # T: a node must be down this long before healing starts (avoids flapping)
    parallel: int = 4  # shards rebuilt at the same time
    poll_s: float = 0.25

    @classmethod
    def from_dict(cls, d: dict | None) -> "HealConfig":
        return cls(**(d or {}))


class Healer:
    def __init__(self, router, cfg: HealConfig | None = None, log=None):
        self.r = router
        self.cfg = cfg or HealConfig()
        self.log = log or (lambda event: None)
        self.handled: set[int] = set()
        shards = router.man["shards"]
        self.sizes = np.array([s["size"] for s in shards])
        self.value = np.array([(s.get("w") or 0.0) * (s["u"] if s.get("u") is not None else 1.0) for s in shards])
        self.events: list[dict] = []
        self.bytes_moved = 0

    def _event(self, kind: str, **fields) -> None:
        e = {"event": kind, "t": time.time(), **fields}
        self.events.append(e)
        self.log(e)

    # ------------------------------------------------------------------ main loop

    async def run(self) -> None:
        while True:
            now = time.time()
            down_since = {}
            for e in self.r.events:
                if e["event"] == "down":
                    down_since[e["node"]] = e["t"]
                elif e["event"] == "up":
                    down_since.pop(e["node"], None)
            for n, t in sorted(down_since.items(), key=lambda kv: kv[1]):
                if n not in self.handled and not self.r.up[n] and now - t >= self.cfg.down_for_s:
                    self.handled.add(n)
                    await self.heal_node(n)
            await asyncio.sleep(self.cfg.poll_s)

    async def heal_node(self, dead: int) -> dict:
        t0 = time.time()
        moved0 = self.bytes_moved
        alive = self.r.alive() - {dead}
        self._event("heal_start", node=dead, alive=sorted(alive))
        if not alive:
            self._event("heal_done", node=dead, seconds=0.0, rebuilt=0, lost=0, mb=0.0)
            return {}
        sem = asyncio.Semaphore(self.cfg.parallel)

        # 1) full copies first (restores service), most valuable shards first; targets chosen up front.
        copy_jobs = sorted((s for s, info in enumerate(self.r.shards) if dead in info.copies),
                           key=lambda s: -self.value[s])
        tally = {n: 0 for n in alive}
        targets = {}
        for s in copy_jobs:
            targets[s] = self._pick_target(s, alive, tally)
            if targets[s] is not None:
                tally[targets[s]] += int(self.sizes[s])
        copy_res = await asyncio.gather(*(self._guard(sem, self._copy(s, dead, alive, targets[s])) for s in copy_jobs))
        copies_s = time.time() - t0  # every lost full copy is back: service (and normal cost) restored
        self._event("copies_done", node=dead, seconds=copies_s)

        # 2) then backup pieces (restores resilience).
        piece_jobs = sorted((s for s, info in enumerate(self.r.shards) if dead in info.piece_nodes),
                            key=lambda s: -self.value[s])
        piece_res = await asyncio.gather(*(self._guard(sem, self._piece(s, dead, alive)) for s in piece_jobs))

        summary = {
            "node": dead, "seconds": time.time() - t0, "copies_s": copies_s,
            "rebuilt": sum(1 for r in copy_res if r == "ok"), "incomplete": sum(1 for r in copy_res if r == "partial"),
            "lost": sum(1 for r in copy_res if r == "lost"), "skipped": sum(1 for r in copy_res if r == "skipped"),
            "pieces_restored": sum(1 for r in piece_res if r == "ok"),
            "pieces_lost": sum(1 for r in piece_res if r == "lost"),
            "errors": sum(1 for r in copy_res + piece_res if r == "error"),
            "mb": (self.bytes_moved - moved0) / 1e6,
        }
        self._event("heal_done", **summary)
        return summary

    async def _guard(self, sem, coro):
        async with sem:
            try:
                return await coro
            except Exception as e:  # one failed rebuild must not stop the others
                self._event("heal_error", error=f"{type(e).__name__}: {e}")
                return "error"

    # ------------------------------------------------------------------ jobs

    def _held_vectors(self, n: int) -> int:
        return int(sum(self.sizes[s] for s, info in enumerate(self.r.shards) if n in info.copies))

    def _pick_target(self, s: int, alive: set[int], tally: dict[int, int]) -> int | None:
        cands = [n for n in alive if n not in self.r.shards[s].copies]
        if not cands:
            return None
        return min(cands, key=lambda n: (self._held_vectors(n) + tally[n], n))

    async def _copy(self, s: int, dead: int, alive: set[int], target: int | None) -> str:
        info = self.r.shards[s]
        t0 = time.perf_counter()
        live_full = [n for n in info.copies if n in alive]
        live_pieces = [n for n in info.piece_nodes if n in alive]
        if not live_full and not live_pieces:
            info.copies.remove(dead)
            self._event("shard_lost", shard=s)  # every copy and piece is gone: nothing to rebuild from
            return "lost"
        if target is None:
            info.copies.remove(dead)
            self._event("redundancy_not_restored", shard=s)  # still served, but no free node for a new copy
            return "skipped"
        if live_full:
            source, parts = "replica", [await self._fetch(live_full[0], s, False)]
        else:
            source = "pieces"
            parts = await asyncio.gather(*(self._fetch(n, s, True) for n in live_pieces))
        ids, vecs = _merge(parts)
        t_fetch = time.perf_counter() - t0
        await self._load(target, s, False, ids, vecs)
        was_primary = info.copies[0] == dead
        info.copies.remove(dead)
        if was_primary:
            info.copies.insert(0, target)  # the rebuilt copy becomes the shard's new primary (home)
        else:
            info.copies.append(target)
        moved_piece = False
        if target in info.piece_nodes:
            moved_piece = await self._move_piece(s, target, alive)
        complete = len(ids) == int(self.sizes[s])
        self._event("shard_rebuilt", shard=s, source=source, target=target, sources=len(parts), vectors=int(len(ids)),
                    complete=complete, fetch_s=t_fetch, total_s=time.perf_counter() - t0, moved_piece=moved_piece)
        return "ok" if complete else "partial"

    async def _piece(self, s: int, dead: int, alive: set[int]) -> str:
        info = self.r.shards[s]
        info.piece_nodes.remove(dead)
        live_full = [n for n in info.copies if n in alive]
        if not live_full:
            self._event("piece_lost", shard=s)
            return "lost"
        full_ids, full_vecs = await self._fetch(live_full[0], s, False)
        live_pieces = [n for n in info.piece_nodes if n in alive]
        covered = set()
        for ids, _ in await asyncio.gather(*(self._fetch(n, s, True, ids_only=True) for n in live_pieces)):
            covered |= set(ids.tolist())
        missing = np.array([i not in covered for i in full_ids.tolist()], dtype=bool)
        if not missing.any():
            return "ok"
        receiver = self._piece_receiver(s, alive)
        if receiver is None:
            self._event("piece_lost", shard=s, reason="no receiver")
            return "lost"
        add_ids, add_vecs = full_ids[missing], full_vecs[missing]
        if receiver in info.piece_nodes:
            old_ids, old_vecs = await self._fetch(receiver, s, True)
            add_ids, add_vecs = _merge([(old_ids, old_vecs), (add_ids, add_vecs)])
        await self._load(receiver, s, True, add_ids, add_vecs)
        if receiver not in info.piece_nodes:
            info.piece_nodes.append(receiver)
        self._event("piece_restored", shard=s, receiver=receiver, vectors=int(missing.sum()))
        return "ok"

    def _piece_receiver(self, s: int, alive: set[int], exclude: int | None = None) -> int | None:
        info = self.r.shards[s]
        cands = [n for n in alive if n not in info.copies and n != exclude]
        if not cands:
            return None
        return min(cands, key=lambda n: (self._held_vectors(n), n))

    async def _move_piece(self, s: int, holder: int, alive: set[int]) -> bool:
        """The holder now has a full copy of s: move its backup piece of s to another node."""
        info = self.r.shards[s]
        receiver = self._piece_receiver(s, alive, exclude=holder)
        if receiver is None:
            return False
        parts = [await self._fetch(holder, s, True)]
        if receiver in info.piece_nodes:
            parts.append(await self._fetch(receiver, s, True))
        ids, vecs = _merge(parts)
        await self._load(receiver, s, True, ids, vecs)
        if receiver not in info.piece_nodes:
            info.piece_nodes.append(receiver)
        info.piece_nodes.remove(holder)
        await self.r.clients[holder].post("/drop", json={"shard": s, "piece": True})
        return True

    # ------------------------------------------------------------------ transfers

    async def _fetch(self, n: int, s: int, piece: bool, ids_only: bool = False):
        params = {"shard": s, "piece": str(piece).lower(), "ids_only": str(ids_only).lower()}
        r = await self.r.clients[n].get("/export", params=params, timeout=120)
        r.raise_for_status()
        self.bytes_moved += len(r.content)
        return transfer.unpack(r.content)

    async def _load(self, n: int, s: int, piece: bool, ids, vecs) -> None:
        body = transfer.pack(ids, vecs)
        r = await self.r.clients[n].post("/load_raw", params={"shard": s, "piece": str(piece).lower()},
                                         content=body, timeout=300)
        r.raise_for_status()
        self.bytes_moved += len(body)


def _merge(parts) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate (ids, vectors) parts, dropping duplicate ids."""
    ids = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0, np.int64)
    vecs = np.concatenate([p[1] for p in parts]) if parts else np.zeros((0, 0), np.float32)
    _, first = np.unique(ids, return_index=True)
    first.sort()
    return ids[first], vecs[first]
