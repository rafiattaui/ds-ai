"""Run a failure scenario against real shard nodes and log every query.

    uv run python experiments/run_scenario.py experiments/scenarios/kill2_N4.yaml
    uv run python experiments/run_scenario.py experiments/scenarios/kill2_N4.yaml --subsample 2000 --backend process
Options: --config sim/config.yaml  --layouts hybrid,semantic  --backend docker|process  --no-report

For each layout in the scenario:
  1. start the cluster (Docker containers, or local processes with --backend process)
  2. start the router in this process (pinned to the free fast cores on Linux)
  3. HEALTHY: answer every test question
  4. for each set of nodes to kill: kill them, wait until the router has detected it, answer every test
     question again (FAILED), then revive them and wait until they are back
  5. stop the cluster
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
        eps = json.loads(docker_cluster.paths(self.dir.resolve())[1].read_text(encoding="utf-8"))
        self.free_cores = eps["free_cores"]
        return eps["host"]

    def kill(self, nodes):
        for n in nodes:
            subprocess.run(["docker", "kill", f"{docker_cluster.PROJECT}-node{n}"], check=False, capture_output=True)

    def revive(self, nodes):
        for n in nodes:
            subprocess.run(["docker", "start", f"{docker_cluster.PROJECT}-node{n}"], check=True, capture_output=True)

    def down(self):
        docker_cluster.main(["down", str(self.dir)])


class ProcessCluster:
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


async def run_pass(router: Router, vectors: np.ndarray, qids: np.ndarray, k: int, concurrency: int, tag: dict,
                   log) -> float:
    """Answer every query once with `concurrency` in flight; log one line per query. Returns seconds."""
    sem = asyncio.Semaphore(concurrency)
    records: list[dict | None] = [None] * len(vectors)

    async def one(i: int):
        async with sem:
            t = time.time()
            r = await router.query(vectors[i], k)
            records[i] = {"type": "query", **tag, "q": i, "qid": int(qids[i]), "t": t, **r}

    t0 = time.perf_counter()
    await asyncio.gather(*(one(i) for i in range(len(vectors))))
    for rec in records:
        log(rec)
    return time.perf_counter() - t0


def kill_sets(n_nodes: int, failures: dict) -> list[tuple[int, ...]]:
    """`sets: all` = every combination (like the simulation); `{sample: n, seed: s}` = a seeded random subset;
    or an explicit list like [[1, 2], [0, 3]]."""
    every = list(itertools.combinations(range(n_nodes), failures["kill"]))
    spec = failures["sets"]
    if spec == "all":
        return every
    if isinstance(spec, dict):
        return sorted(random.Random(spec.get("seed", 0)).sample(every, min(spec["sample"], len(every))))
    return [tuple(s) for s in spec]


async def wait_for(cond, timeout: float, step: float = 0.05) -> float:
    """Wait until cond() is true; return seconds waited (raises on timeout)."""
    t0 = time.monotonic()
    while not cond():
        if time.monotonic() - t0 > timeout:
            raise TimeoutError
        await asyncio.sleep(step)
    return time.monotonic() - t0


async def run_layout(name: str, layout_dir: Path, sc: dict, rt: Runtime, vectors, qids, cluster, log) -> None:
    N, k, conc = sc["nodes"], sc["k"], sc["concurrency"]
    urls = cluster.up()
    pinned = cluster.free_cores and hasattr(os, "sched_setaffinity")
    original_cores = os.sched_getaffinity(0) if pinned else None
    if pinned:
        os.sched_setaffinity(0, cluster.free_cores[:2])  # router + traffic on the fastest free cores
    limits = httpx.Limits(max_connections=64, max_keepalive_connections=64)
    clients = [httpx.AsyncClient(base_url=u, timeout=rt.request_timeout_s, limits=limits) for u in urls]
    router = Router(layout_dir, urls, rt, clients=clients, seed=0)
    try:
        await router.start(wait_s=180)
        for p in range(sc.get("healthy_passes", 1)):
            secs = await run_pass(router, vectors, qids, k, conc, {"layout": name, "phase": "healthy",
                                                                     "pass": p, "kill_set": []}, log)
            print(f"  [{name}] healthy pass {p}: {len(vectors)} queries in {secs:.1f}s")

        sets = kill_sets(N, sc["failures"])
        f = sc["failures"]
        for ks in sets:
            t_kill = time.time()
            cluster.kill(ks)
            detect = await wait_for(lambda: all(not router.up[n] for n in ks),
                                    timeout=rt.heartbeat_s * (rt.misses + 4) + 5)
            log({"type": "event", "layout": name, "event": "killed", "kill_set": list(ks), "t": t_kill,
                 "detect_s": detect})
            await asyncio.sleep(f.get("settle_s", 0))
            secs = await run_pass(router, vectors, qids, k, conc, {"layout": name, "phase": "failed", "pass": 0,
                                                                     "kill_set": list(ks)}, log)
            print(f"  [{name}] killed {list(ks)} (detected in {detect:.2f}s): pass in {secs:.1f}s")
            cluster.revive(ks)
            back = await wait_for(lambda: all(router.up[n] for n in ks) and not (set(ks) & router.suspect),
                                  timeout=180, step=0.2)
            log({"type": "event", "layout": name, "event": "revived", "kill_set": list(ks), "t": time.time(),
                 "back_s": back})
        log({"type": "router_events", "layout": name, "events": router.events})
    finally:
        await router.close()
        await asyncio.gather(*(c.aclose() for c in clients))
        cluster.down()
        if original_cores:
            os.sched_setaffinity(0, original_cores)  # the next layout's router gets its own free cores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario")
    ap.add_argument("--config", default="sim/config.yaml")
    ap.add_argument("--subsample", type=int, default=None)
    ap.add_argument("--layouts", default=None, help="comma-separated subset of the scenario's layouts")
    ap.add_argument("--backend", choices=["docker", "process"], default=None)
    ap.add_argument("--sample-sets", type=int, default=None,
                    help="run only N seeded-random failure sets (quick check; means then differ from sim's)")
    ap.add_argument("--no-report", action="store_true")
    a = ap.parse_args()

    sc = yaml.safe_load(Path(a.scenario).read_text(encoding="utf-8"))
    if a.sample_sets:
        sc["failures"]["sets"] = {"sample": a.sample_sets, "seed": 0}  # recorded in the run header
    cfg = load_config(a.config, a.subsample)
    data = data_dir(cfg)
    backend = a.backend or sc["cluster"]["backend"]
    layouts = a.layouts.split(",") if a.layouts else sc["layouts"]
    rt = Runtime.from_dict(sc.get("runtime"))
    skipped = [f for f in NOT_IMPLEMENTED if getattr(rt, f)]
    if skipped:
        print(f"WARNING: runtime flags not implemented yet, ignored: {skipped}")

    dirs = {L: data / "configs" / f"{L}_N{sc['nodes']}" for L in layouts}
    missing = [str(d) for d in dirs.values() if not (d / "manifest.json").exists()]
    if missing:
        raise SystemExit("export these layouts first (prep.export --nodes {}):\n  ".format(sc["nodes"])
                         + "\n  ".join(missing))

    n_sets = len(kill_sets(sc["nodes"], sc["failures"]))
    print(f"{sc['name']}: {len(layouts)} layouts x (1 healthy + {n_sets} failure sets) passes "
          f"over the test questions, backend={backend}")
    vectors = np.load(data / "test_vectors.npy")
    import pandas as pd
    qids = pd.read_parquet(data / "test.parquet", columns=["qid"])["qid"].to_numpy()

    out = ROOT / "results" / "scenarios" / sc["name"] / data.name / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    run_file = out / "run.jsonl"
    with run_file.open("w", encoding="utf-8") as fh:
        def log(rec: dict):
            fh.write(json.dumps(rec, default=float) + "\n")

        log({"type": "header", **run_header(cfg, "scenario", scenario=sc, backend=backend, layouts=layouts,
                                            data=str(data.relative_to(ROOT) if data.is_absolute() else data))})
        for i, L in enumerate(layouts):
            print(f"== {L}: {dirs[L]}")
            cl = (DockerCluster(dirs[L], sc["cluster"]["cores_per_node"], build=(i == 0)) if backend == "docker"
                  else ProcessCluster(dirs[L], sc["nodes"]))
            asyncio.run(run_layout(L, dirs[L], sc, rt, vectors, qids, cl, log))
            fh.flush()
    print(f"-> {run_file}")

    if not a.no_report:
        sys.path.insert(0, str(ROOT / "analysis"))
        import scenario_report
        scenario_report.report(run_file, a.config, a.subsample)


if __name__ == "__main__":
    main()
