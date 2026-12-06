"""Network-condition scenarios, end to end on an in-process toy cluster (emulated delay, no Docker)."""

import asyncio
import sys
from pathlib import Path

import httpx
import numpy as np
from toy import make_layout

from node.app import create_app
from router.core import Runtime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
from run_scenario import EmulatedNetwork, run_layout_network  # noqa: E402

DELAY_MS = 80


class ToyCluster(EmulatedNetwork):
    free_cores: list[int] = []

    def __init__(self, out, n):
        self.out, self.N = out, n

    def up(self):
        return [f"http://node{i}" for i in range(self.N)]

    def transports(self, limits, n):
        return self.make_transports([httpx.ASGITransport(app=create_app(self.out, i)) for i in range(n)])

    def down(self):
        pass


def test_network_condition_delays_only_the_shaped_node_and_is_removed_after(tmp_path):
    v, sh = make_layout(tmp_path, hybrid=False)
    sc = {"nodes": 3, "k": 3, "concurrency": 2,
          "failures": {"mode": "network", "passes": 1, "warmup_queries": 5,
                       "conditions": [{"name": "none"}, {"name": "slow0", "delay_ms": DELAY_MS, "nodes": [0]},
                                      {"name": "again"}]}}
    recs, cluster = [], ToyCluster(tmp_path, 3)
    traffic = np.arange(30)
    asyncio.run(run_layout_network("toy", tmp_path, sc, Runtime(heartbeat_s=0.05, p2c=False), v,
                                   np.arange(len(v)), traffic, cluster, recs.append))
    q = [r for r in recs if r["type"] == "query"]
    by = {c: [r for r in q if r["phase"] == c] for c in ("none", "slow0", "again")}
    assert all(len(rs) == len(traffic) for rs in by.values())
    for c in ("none", "again"):  # no emulation before, and none left after the condition
        assert max(r["latency_ms"] for r in by[c]) < DELAY_MS
    via0 = [r for r in by["slow0"] if 0 in r["node_ms"]]
    other = [r for r in by["slow0"] if 0 not in r["node_ms"]]
    assert via0 and other
    assert min(r["latency_ms"] for r in via0) >= DELAY_MS
    assert max(r["latency_ms"] for r in other) < DELAY_MS
    assert all(r["ids"][0] == i for i, r in zip(traffic, by["slow0"]))  # delay changes latency, not answers
    events = [r for r in recs if r.get("event") == "network"]
    assert [e["condition"] for e in events] == ["none", "slow0", "again"] and events[1]["shaped_nodes"] == [0]
