"""Scenario files parse and choose the right failure sets."""

import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
from run_scenario import kill_sets, resolve_kill  # noqa: E402

from router.core import Runtime  # noqa: E402


def test_all_sets_match_the_simulation():
    assert len(kill_sets(8, {"kill": 4, "sets": "all"})) == 70
    assert len(kill_sets(4, {"kill": 2, "sets": "all"})) == 6


def test_sample_is_seeded_distinct_and_sorted():
    a = kill_sets(8, {"kill": 4, "sets": {"sample": 10, "seed": 0}})
    assert a == kill_sets(8, {"kill": 4, "sets": {"sample": 10, "seed": 0}})
    assert len(set(a)) == 10 and a == sorted(a) and all(len(s) == 4 for s in a)


def test_explicit_sets():
    assert kill_sets(4, {"kill": 2, "sets": [[1, 2]]}) == [(1, 2)]


def test_kill_fraction_scales_with_nodes():
    assert [resolve_kill(0.5, n) for n in (2, 4, 6, 8)] == [1, 2, 3, 4]
    assert resolve_kill(4, 8) == 4 and resolve_kill(0.1, 4) == 1
    assert len(kill_sets(6, {"kill": 0.5, "sets": "all"})) == 20


@pytest.mark.parametrize("path", sorted((ROOT / "experiments" / "scenarios").glob("*.yaml")), ids=lambda p: p.stem)
def test_scenario_files_are_valid(path):
    sc = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("name", "layouts", "nodes", "k", "concurrency", "failures", "runtime", "cluster"):
        assert key in sc, key
    Runtime.from_dict(sc["runtime"])  # rejects unknown flags
    f = sc["failures"]
    mode = f.get("mode")
    counts = sc["nodes"] if isinstance(sc["nodes"], list) else [sc["nodes"]]
    assert len(counts) == 1 or mode is None, "node-count sweeps are for kill-set scenarios only"
    for N in counts:
        assert N * sc["cluster"]["cores_per_node"] <= 10, "nodes must fit on the GB10's 10 fast cores"
        if mode == "sequential":
            for seq in f["sequences"]:
                assert len(set(seq)) == len(seq) < N and all(0 <= n < N for n in seq)
            assert f["gap_s"] > sc.get("healing", {}).get("down_for_s", 0), "healing must be able to start in the gap"
        elif mode == "network":
            names = [c["name"] for c in f["conditions"]]
            assert len(set(names)) == len(names)
            for c in f["conditions"]:
                assert set(c) <= {"name", "delay_ms", "jitter_ms", "loss_pct", "nodes"}, c
                nodes = c.get("nodes", "all")
                assert nodes == "all" or all(0 <= n < N for n in nodes)
        else:
            assert 1 <= resolve_kill(f["kill"], N) < N
