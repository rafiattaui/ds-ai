"""Run a failure scenario against real shard nodes and log every query.

    uv run python experiments/run_scenario.py experiments/scenarios/kill2_N4.yaml
    uv run python experiments/run_scenario.py experiments/scenarios/kill2_N4.yaml --subsample 2000 --backend process
Options: --config sim/config.yaml  --layouts hybrid,semantic  --backend docker|process  --sample-sets N
         --nodes 2,4    (override the scenario's node count(s))
         --runtime hedge=true --runtime self_healing=false   (override runtime flags; recorded in the log)
         --failures gap_s=6   (override a value of the scenario's `failures:` block; recorded in the log)
         --no-report

Traffic (scenario `traffic:` block): by default every test question once per pass, in order. With
`zipf: a > 0`, `queries: n` questions are drawn with Zipf-skewed topic popularity (seeded), the same sequence
in every pass, so a few topics are hot.

Failure modes (scenario `failures:` block)
  kill sets (default)   HEALTHY pass(es), then for each set of nodes: kill them together, wait until the
                        router has detected it, run a FAILED pass, revive them, wait until they are back.
                        `kill` is a node count, or a fraction of the nodes (0.5 = half), or a list of
                        counts (`kill: [1, 2, 3]`: every set of 1, then of 2, then of 3 nodes, on one
                        cluster with shared healthy passes; reported per count). With `nodes: [2, 4, 6, 8]`
                        the whole scenario runs at each node count (scaling sweep; layouts exported per N).
  mode: network         no node fails; per network condition (delay +- jitter, packet loss, on all or some
                        nodes) `passes` passes. Docker: real `tc netem` in the containers; process backend:
                        emulated in the router's HTTP transport (delay and jitter only roughly the same).
  mode: sequential      continuous traffic; per sequence (fresh cluster each): healthy for `healthy_s`, kill
                        the first node, `gap_s` later the second, ... then observe for `observe_s`. With
                        runtime `self_healing: true` the controller rebuilds lost data meanwhile, so the
                        effect of healing on the NEXT failure is measured (run once with and once without).
                        `sequences: all_pairs` = every pair of nodes (C(N, 2) sequences).
Progress: every pass / failure set / sequence prints one line at once (stdout is line-buffered, also through a
pipe or tee), with the count done, the time elapsed and an estimate of the time left for the whole run.
Every query is one JSON line in results/scenarios/<name>/<data>/<timestamp>/run.jsonl (first line = header
with the full scenario, data config and git commit). Metrics are computed afterwards by
analysis/scenario_report.py, never here.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import cluster as docker_cluster  # noqa: E402  (experiments/cluster.py)
from prep.config import data_dir, load_config, run_header  # noqa: E402
from controller.healer import HealConfig, Healer  # noqa: E402
from router.core import NOT_IMPLEMENTED, Router, Runtime  # noqa: E402


# --------------------------------------------------------------------------------------------- clusters


class DockerCluster:
    """One container per node, via experiments/cluster.py."""

    def __init__(self, layout_dir: Path, cores_per_node: int, build: bool):
        self.dir, self.cores, self.build = layout_dir, cores_per_node, build
        self.free_cores: list[int] = []

    def up(self) -> list[str]:
        args = ["up", str(self.dir), "--cores-per-node", str(self.cores)] + ([] if self.build else ["--no-build"])
        docker_cluster.main(args)
        self.build = False  # build the image once per run
        eps = json.loads(docker_cluster.paths(self.dir.resolve())[1].read_text(encoding="utf-8"))
        self.free_cores = eps["free_cores"]
        return eps["host"]

    def transports(self, limits, n):
        return [None] * n  # default httpx transports; network conditions are applied inside the containers

    def shape(self, nodes, delay_ms=0.0, jitter_ms=0.0, loss_pct=0.0):
        docker_cluster.shape(nodes, delay_ms, jitter_ms, loss_pct)

    def unshape(self, nodes):
        docker_cluster.clear(nodes)

    def kill(self, nodes):
        for n in nodes:
            subprocess.run(["docker", "kill", f"{docker_cluster.PROJECT}-node{n}"], check=False, capture_output=True)

    def revive(self, nodes):
        for n in nodes:
            subprocess.run(["docker", "start", f"{docker_cluster.PROJECT}-node{n}"], check=True, capture_output=True)

    def down(self):
        docker_cluster.main(["down", str(self.dir)])


class ShapedTransport(httpx.AsyncBaseTransport):
    """Stand-in for tc netem when nodes are not containers: delays every reply from one node by
    delay +- uniform jitter; with probability loss_pct adds a 200 ms stall (roughly one TCP retransmission)."""

    def __init__(self, inner: httpx.AsyncBaseTransport, seed: int = 0):
        self.inner, self.rng = inner, random.Random(seed)
        self.delay_ms = self.jitter_ms = self.loss_pct = 0.0

    async def handle_async_request(self, request):
        response = await self.inner.handle_async_request(request)
        d = self.delay_ms + (self.rng.uniform(-self.jitter_ms, self.jitter_ms) if self.jitter_ms else 0.0)
        if self.loss_pct and self.rng.random() < self.loss_pct / 100:
            d += 200.0
        if d > 0:
            await asyncio.sleep(d / 1000)
        return response

    async def aclose(self):
        await self.inner.aclose()


class EmulatedNetwork:
    """Network conditions applied in the router's HTTP transports (process backend, tests)."""

    def make_transports(self, inners) -> list[ShapedTransport]:
        self.shaped = [ShapedTransport(t, seed=i) for i, t in enumerate(inners)]
        return self.shaped

    def shape(self, nodes, delay_ms=0.0, jitter_ms=0.0, loss_pct=0.0):
        for n in nodes:
            self.shaped[n].delay_ms, self.shaped[n].jitter_ms, self.shaped[n].loss_pct = delay_ms, jitter_ms, loss_pct

    def unshape(self, nodes):
        self.shape(nodes)


class ProcessCluster(EmulatedNetwork):
    """One local uvicorn process per node: same node code, no Docker or core pinning. For laptops."""

    def __init__(self, layout_dir: Path, n_nodes: int, port_base: int = 8100):
        self.dir, self.N, self.base = layout_dir, n_nodes, port_base
        self.procs: dict[int, subprocess.Popen] = {}
        self.free_cores: list[int] = []

    def _start(self, i: int):
        env = {**os.environ, "NODE_ID": str(i), "LAYOUT_DIR": str(self.dir), "FAISS_THREADS": "1"}
        self.procs[i] = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "--factory", "node.app:from_env", "--port", str(self.base + i),
             "--log-level", "warning"], cwd=ROOT, env=env)

    def up(self) -> list[str]:
        for i in range(self.N):
            self._start(i)
        return [f"http://127.0.0.1:{self.base + i}" for i in range(self.N)]

    def transports(self, limits, n):
        return self.make_transports([httpx.AsyncHTTPTransport(limits=limits) for _ in range(n)])

    def kill(self, nodes):
        for n in nodes:
            self.procs[n].kill()
            self.procs[n].wait()

    def revive(self, nodes):
        for n in nodes:
            self._start(n)

    def down(self):
        self.kill([n for n, p in self.procs.items() if p.poll() is None])


# --------------------------------------------------------------------------------------------- traffic


def traffic_indices(sc: dict, data: Path, n_test: int) -> np.ndarray:
    """Which test questions are asked, in order. Uniform: each once. Zipf: a seeded, skewed sample."""
    import pandas as pd

    from sim.common import zipf_weights

    t = sc.get("traffic") or {}
    a, n, seed = float(t.get("zipf", 0.0)), t.get("queries"), int(t.get("seed", 0))
    if a == 0 and not n:
        return np.arange(n_test)
    topics = pd.read_parquet(data / "test.parquet", columns=["topic"])["topic"].to_numpy()
    universe = pd.read_parquet(data / "chunks.parquet", columns=["topic"])["topic"].unique()
    w = zipf_weights(topics, a, seed, universe)
    return np.random.default_rng(seed).choice(n_test, size=int(n or n_test), replace=True, p=w)


async def run_pass(router: Router, vectors: np.ndarray, qids: np.ndarray, traffic: np.ndarray, k: int,
                   concurrency: int, tag: dict, log) -> float:
    """Ask every question in `traffic` once with `concurrency` in flight; one log line each. Returns seconds."""
    sem = asyncio.Semaphore(concurrency)
    records: list[dict | None] = [None] * len(traffic)

    async def one(pos: int):
        q = int(traffic[pos])
        async with sem:
            t = time.time()
            r = await router.query(vectors[q], k)
            records[pos] = {"type": "query", **tag, "q": q, "qid": int(qids[q]), "t": t, **r}

    t0 = time.perf_counter()
    await asyncio.gather(*(one(p) for p in range(len(traffic))))
    for rec in records:
        log(rec)
    return time.perf_counter() - t0


async def run_continuous(router: Router, vectors, qids, traffic, k: int, concurrency: int, until: float,
                         tag: dict, log) -> int:
    """Keep `concurrency` queries in flight, cycling through `traffic`, until wall-clock time `until`.
    The tag dict is read at each query, so a caller can change the phase while traffic runs."""
    counter = itertools.count()
    done = 0

    async def worker():
        nonlocal done
        while time.time() < until:
            q = int(traffic[next(counter) % len(traffic)])
            t = time.time()
            r = await router.query(vectors[q], k)
            log({"type": "query", **tag, "q": q, "qid": int(qids[q]), "t": t, **r})
            done += 1

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return done


def resolve_kill(kill, n_nodes: int) -> int:
    """`kill` = a node count, or a fraction of the nodes below 1 (0.5 = half, rounded down, at least 1)."""
    if isinstance(kill, float) and kill < 1:
        return max(1, int(kill * n_nodes))
    return int(kill)


def kill_counts(kill, n_nodes: int) -> list[int]:
    """`kill: [1, 2, 3]` = a sweep over the number of dead nodes; a single value = one count."""
    return [resolve_kill(k, n_nodes) for k in (kill if isinstance(kill, list) else [kill])]


def kill_sets(n_nodes: int, failures: dict) -> list[tuple[int, ...]]:
    """`sets: all` = every combination (like the simulation); `{sample: n, seed: s}` = a seeded random subset
    (per kill count); or an explicit list like [[1, 2], [0, 3]]."""
    spec = failures["sets"]
    out: list[tuple[int, ...]] = []
    for kd in kill_counts(failures["kill"], n_nodes):
        every = list(itertools.combinations(range(n_nodes), kd))
        if spec == "all":
            out += every
        elif isinstance(spec, dict):
            out += sorted(random.Random(spec.get("seed", 0)).sample(every, min(spec["sample"], len(every))))
        else:
            return [tuple(s) for s in spec]
    return out


def sequences(failures: dict, n_nodes: int) -> list[list[int]]:
    """Sequential failures: an explicit list like [[0, 1], [3, 2]], or `all_pairs` = every pair of nodes."""
    spec = failures["sequences"]
    if spec == "all_pairs":
        return [list(p) for p in itertools.combinations(range(n_nodes), 2)]
    return [list(s) for s in spec]


def clock(seconds: float) -> str:
    s = int(max(0, seconds))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


class Progress:
    """Counts the run's units (passes, failure sets, sequences) and estimates the time left."""

    def __init__(self, total: int):
        self.total, self.done, self.t0 = total, 0, time.monotonic()

    def step(self) -> str:
        if not self.total:
            return ""
        self.done += 1
        elapsed = time.monotonic() - self.t0
        left = elapsed / self.done * (self.total - self.done)
        return (f"| {self.done}/{self.total} ({self.done / self.total:.0%}), {clock(elapsed)} elapsed, "
                f"~{clock(left)} left")


async def wait_for(cond, timeout: float, step: float = 0.05) -> float:
    """Wait until cond() is true; return seconds waited (raises on timeout)."""
    t0 = time.monotonic()
    while not cond():
        if time.monotonic() - t0 > timeout:
            raise TimeoutError
        await asyncio.sleep(step)
    return time.monotonic() - t0


class Session:
    """A started cluster plus a router pinned to the free fast cores; undone on exit."""

    def __init__(self, cluster, layout_dir: Path, rt: Runtime):
        self.cluster, self.dir, self.rt = cluster, layout_dir, rt

    async def __aenter__(self) -> Router:
        urls = self.cluster.up()
        pinned = self.cluster.free_cores and hasattr(os, "sched_setaffinity")
        self.original_cores = os.sched_getaffinity(0) if pinned else None
        if pinned:
            os.sched_setaffinity(0, self.cluster.free_cores[:2])  # router + traffic on the fastest free cores
        limits = httpx.Limits(max_connections=64, max_keepalive_connections=64)
        transports = self.cluster.transports(limits, len(urls))
        self.clients = [httpx.AsyncClient(base_url=u, timeout=self.rt.request_timeout_s, limits=limits, transport=tr)
                        for u, tr in zip(urls, transports)]
        self.router = Router(self.dir, urls, self.rt, clients=self.clients, seed=0)
        await self.router.start(wait_s=180)
        return self.router

    async def __aexit__(self, *exc):
        await self.router.close()
        await asyncio.gather(*(c.aclose() for c in self.clients))
        self.cluster.down()
        if self.original_cores:
            os.sched_setaffinity(0, self.original_cores)  # the next layout's router gets its own free cores


async def run_layout_kills(name: str, layout_dir: Path, sc: dict, rt: Runtime, vectors, qids, traffic, cluster,
                           log, progress: Progress | None = None) -> None:
    progress = progress or Progress(0)
    N, k, conc = sc["nodes"], sc["k"], sc["concurrency"]
    async with Session(cluster, layout_dir, rt) as router:
        for p in range(sc.get("healthy_passes", 1)):
            secs = await run_pass(router, vectors, qids, traffic, k, conc,
                                  {"layout": name, "nodes": N, "phase": "healthy", "pass": p, "kill_set": []}, log)
            print(f"  [{name}] healthy pass {p}: {len(traffic)} queries in {secs:.1f}s  {progress.step()}")
        f = sc["failures"]
        sets = kill_sets(N, f)
        for i, ks in enumerate(sets, 1):
            t_kill = time.time()
            cluster.kill(ks)
            detect = await wait_for(lambda: all(not router.up[n] for n in ks),
                                    timeout=rt.heartbeat_s * (rt.misses + 4) + 5)
            log({"type": "event", "layout": name, "nodes": N, "event": "killed", "kill_set": list(ks), "t": t_kill,
                 "detect_s": detect})
            await asyncio.sleep(f.get("settle_s", 0))
            secs = await run_pass(router, vectors, qids, traffic, k, conc,
                                  {"layout": name, "nodes": N, "phase": "failed", "pass": 0, "kill_set": list(ks)},
                                  log)
            print(f"  [{name}] set {i}/{len(sets)}: killed {list(ks)} (detected in {detect:.2f}s): pass in "
                  f"{secs:.1f}s  {progress.step()}")
            cluster.revive(ks)
            back = await wait_for(lambda: all(router.up[n] for n in ks) and not (set(ks) & router.suspect),
                                  timeout=180, step=0.2)
            log({"type": "event", "layout": name, "nodes": N, "event": "revived", "kill_set": list(ks),
                 "t": time.time(), "back_s": back})
        log({"type": "router_events", "layout": name, "nodes": N, "events": router.events})


async def run_layout_sequential(name: str, layout_dir: Path, sc: dict, rt: Runtime, vectors, qids, traffic,
                                cluster, log, progress: Progress | None = None) -> None:
    progress = progress or Progress(0)
    k, conc, f = sc["k"], sc["concurrency"], sc["failures"]
    heal_cfg = HealConfig.from_dict(sc.get("healing"))
    seqs = sequences(f, sc["nodes"])
    for i, seq in enumerate(seqs):
        async with Session(cluster, layout_dir, rt) as router:  # fresh cluster for every sequence
            healer = heal_task = None
            if rt.self_healing:
                healer = Healer(router, heal_cfg,
                                log=lambda e, i=i: log({"type": "heal", "layout": name, "seq": i, **e}))
                heal_task = asyncio.create_task(healer.run())
            tag = {"layout": name, "seq": i, "sequence": list(seq), "phase": "healthy", "kill_set": []}
            try:
                await run_continuous(router, vectors, qids, traffic, k, conc, time.time() + f.get("healthy_s", 5),
                                     tag, log)
                for j, node in enumerate(seq):
                    t_kill = time.time()
                    cluster.kill([node])
                    log({"type": "event", "layout": name, "seq": i, "event": "killed", "node": int(node),
                         "order": j, "t": t_kill})
                    tag.update(phase=f"after_kill{j + 1}", kill_set=[int(x) for x in seq[:j + 1]])
                    dur = f["gap_s"] if j < len(seq) - 1 else f["observe_s"]
                    n = await run_continuous(router, vectors, qids, traffic, k, conc, t_kill + dur, tag, log)
                    last = f"  {progress.step()}" if j == len(seq) - 1 else ""
                    print(f"  [{name}] seq {i + 1}/{len(seqs)}: killed node {node} -> {n} queries in {dur:.0f}s{last}")
            finally:
                if heal_task:
                    heal_task.cancel()
                    try:
                        await heal_task
                    except asyncio.CancelledError:
                        pass
                log({"type": "router_events", "layout": name, "seq": i, "events": router.events})


def condition_nodes(spec, n_nodes: int) -> list[int]:
    return list(range(n_nodes)) if spec in (None, "all") else [int(n) for n in spec]


SHAPE_KEYS = ("delay_ms", "jitter_ms", "loss_pct")


async def run_layout_network(name: str, layout_dir: Path, sc: dict, rt: Runtime, vectors, qids, traffic, cluster,
                             log, progress: Progress | None = None) -> None:
    progress = progress or Progress(0)
    N, k, conc, f = sc["nodes"], sc["k"], sc["concurrency"], sc["failures"]
    async with Session(cluster, layout_dir, rt) as router:
        for c in f["conditions"]:
            nodes = condition_nodes(c.get("nodes"), N)
            shape = {key: float(c.get(key, 0)) for key in SHAPE_KEYS}
            shaped = any(shape.values())
            if shaped:
                cluster.shape(nodes, **shape)
            log({"type": "event", "layout": name, "nodes": N, "event": "network", "condition": c["name"],
                 "shaped_nodes": nodes if shaped else [], **shape, "t": time.time()})
            try:
                warm = int(f.get("warmup_queries", 0))
                if warm:  # refill the router's latency window (the hedging threshold) under the new condition
                    await run_pass(router, vectors, qids, traffic[:warm], k, conc, {}, lambda rec: None)
                for p in range(f.get("passes", 1)):
                    secs = await run_pass(router, vectors, qids, traffic, k, conc,
                                          {"layout": name, "nodes": N, "phase": c["name"], "pass": p, "kill_set": []},
                                          log)
                    print(f"  [{name}] {c['name']} pass {p}: {len(traffic)} queries in {secs:.1f}s  "
                          f"{progress.step()}")
            finally:
                if shaped:
                    cluster.unshape(nodes)
        log({"type": "router_events", "layout": name, "nodes": N, "events": router.events})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario")
    ap.add_argument("--config", default="sim/config.yaml")
    ap.add_argument("--subsample", type=int, default=None)
    ap.add_argument("--layouts", default=None, help="comma-separated subset of the scenario's layouts")
    ap.add_argument("--backend", choices=["docker", "process"], default=None)
    ap.add_argument("--nodes", default=None, help="node count(s) to run, e.g. 8 or 2,4 (overrides the scenario)")
    ap.add_argument("--sample-sets", type=int, default=None,
                    help="run only N seeded-random failure sets (quick check; means then differ from sim's)")
    ap.add_argument("--runtime", action="append", default=[], metavar="FLAG=VALUE",
                    help="override a runtime flag, e.g. hedge=true (repeatable; recorded in the run header)")
    ap.add_argument("--failures", action="append", default=[], metavar="KEY=VALUE",
                    help="override a value of the failures block, e.g. gap_s=6 (repeatable; recorded in the header)")
    ap.add_argument("--no-report", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # progress lines appear at once, also through a pipe or tee

    sc = yaml.safe_load(Path(a.scenario).read_text(encoding="utf-8"))
    mode = sc["failures"].get("mode")  # None = kill sets
    sequential = mode == "sequential"
    if a.nodes:
        counts = [int(x) for x in a.nodes.split(",")]
        sc["nodes"] = counts if len(counts) > 1 else counts[0]  # recorded in the run header
    node_counts = sc["nodes"] if isinstance(sc["nodes"], list) else [sc["nodes"]]
    if len(node_counts) > 1 and mode is not None:
        raise SystemExit("sweeps over node counts are supported for kill-set scenarios only")
    for kv in a.failures:
        key, _, value = kv.partition("=")
        sc["failures"][key.strip()] = yaml.safe_load(value)
    if a.sample_sets and mode is None:
        sc["failures"]["sets"] = {"sample": a.sample_sets, "seed": 0}  # recorded in the run header
    if a.sample_sets and sequential:  # a seeded subset of the sequences, recorded in the run header
        every = sequences(sc["failures"], node_counts[0])
        sc["failures"]["sequences"] = sorted(random.Random(0).sample(every, min(a.sample_sets, len(every))))
    for kv in a.runtime:
        key, _, value = kv.partition("=")
        sc.setdefault("runtime", {})[key.strip()] = yaml.safe_load(value)
    cfg = load_config(a.config, a.subsample)
    data = data_dir(cfg)
    backend = a.backend or sc["cluster"]["backend"]
    layouts = a.layouts.split(",") if a.layouts else sc["layouts"]
    rt = Runtime.from_dict(sc.get("runtime"))
    skipped = [f for f in NOT_IMPLEMENTED if getattr(rt, f)]
    if skipped:
        print(f"WARNING: runtime flags not implemented yet, ignored: {skipped}")

    dirs = {(N, L): data / "configs" / f"{L}_N{N}" for N in node_counts for L in layouts}
    missing = [f"{d}   (prep.export --layout experiments/layouts/{L}.yaml --nodes {N})"
               for (N, L), d in dirs.items() if not (d / "manifest.json").exists()]
    if missing:
        raise SystemExit("export these layouts first:\n  " + "\n  ".join(missing))

    vectors = np.load(data / "test_vectors.npy")
    import pandas as pd
    qids = pd.read_parquet(data / "test.parquet", columns=["qid"])["qid"].to_numpy()
    traffic = traffic_indices(sc, data, len(vectors))
    if sequential:
        n_seq = len(sequences(sc["failures"], node_counts[0]))
        units = len(layouts) * n_seq
        print(f"{sc['name']}: {len(layouts)} layouts x {n_seq} failure sequences, "
              f"self_healing={rt.self_healing}, backend={backend}")
    elif mode == "network":
        f = sc["failures"]
        units = len(layouts) * len(f["conditions"]) * f.get("passes", 1)
        print(f"{sc['name']}: {len(layouts)} layouts x {len(f['conditions'])} network conditions x "
              f"{f.get('passes', 1)} passes of {len(traffic)} queries, hedge={rt.hedge}, backend={backend}")
    else:
        units = 0
        for N in node_counts:
            n_sets = len(kill_sets(N, sc["failures"]))
            units += len(layouts) * (sc.get("healthy_passes", 1) + n_sets)
            dead = "/".join(str(k) for k in kill_counts(sc["failures"]["kill"], N))
            print(f"{sc['name']}: N={N}: {len(layouts)} layouts x ({sc.get('healthy_passes', 1)} healthy + {n_sets} "
                  f"failure sets of {dead} nodes) passes of {len(traffic)} "
                  f"queries, hedge={rt.hedge}, backend={backend}")
    progress = Progress(units)

    out = ROOT / "results" / "scenarios" / sc["name"] / data.name / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    run_file = out / "run.jsonl"
    with run_file.open("w", encoding="utf-8") as fh:
        def log(rec: dict):
            fh.write(json.dumps(rec, default=float) + "\n")

        log({"type": "header", **run_header(cfg, "scenario", scenario=sc, backend=backend, layouts=layouts,
                                            data=str(data.relative_to(ROOT) if data.is_absolute() else data))})
        run = {"sequential": run_layout_sequential, "network": run_layout_network}.get(mode, run_layout_kills)
        first = True
        for N in node_counts:
            sc_n = {**sc, "nodes": N}
            for L in layouts:
                d = dirs[N, L]
                print(f"== {L} (N={N}): {d}")
                cl = (DockerCluster(d, sc["cluster"]["cores_per_node"], build=first) if backend == "docker"
                      else ProcessCluster(d, N))
                first = False
                asyncio.run(run(L, d, sc_n, rt, vectors, qids, traffic, cl, log, progress))
                fh.flush()
    print(f"-> {run_file}")

    if not a.no_report:
        sys.path.insert(0, str(ROOT / "analysis"))
        import scenario_report
        scenario_report.report(run_file, a.config, a.subsample)


if __name__ == "__main__":
    main()
