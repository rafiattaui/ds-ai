"""Cluster helper: core assignment and compose generation (no Docker needed)."""

import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
from cluster import assign_cores, compose_yaml, netem_args, parse_cpus  # noqa: E402

# The real GB10 (from `cluster.py cores`): two clusters of 10; in each, cores 0-4 efficient, 5-9 fast.
FAST = {5, 6, 7, 8, 9, 15, 16, 17, 18, 19}
GB10 = {c: (3_900_000 if c in FAST else 2_810_000) for c in range(20)}
CLUSTERS = {c: c // 10 for c in range(20)}


def test_parse_cpus():
    assert parse_cpus("0-3,8,10-11") == [0, 1, 2, 3, 8, 10, 11]


def test_topology_ignores_this_process_affinity(monkeypatch):
    """Regression: the scenario runner pins itself to 2 cores; node placement must still see every core."""
    import os

    import cluster

    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {18, 19}, raising=False)
    cpus = cluster.online_cpus()
    assert cpus != [18, 19] and len(cpus) == len(set(cpus)) >= min(3, os.cpu_count() or 1)


def test_fast_cores_and_never_split_a_node_across_clusters():
    cores, free, warns = assign_cores(4, 2, GB10, reserve=2, clusters=CLUSTERS)
    assert cores == [[5, 6], [7, 8], [15, 16], [17, 18]]  # not [9, 15], which spans clusters
    assert all(CLUSTERS[cs[0]] == CLUSTERS[cs[1]] for cs in cores)
    assert free[:2] == [9, 19]  # fastest free cores first, for the router and load generator
    assert warns == []


def test_warns_when_nodes_span_core_types():
    _, _, warns = assign_cores(8, 2, GB10, reserve=2, clusters=CLUSTERS)  # 16 cores > 10 fast ones
    assert any("core types" in w for w in warns)
    cores, _, warns = assign_cores(8, 1, GB10, reserve=2, clusters=CLUSTERS)  # 1 core each fits on fast
    assert warns == [] and all(c in FAST for cs in cores for c in cs)


def test_falls_back_to_crossing_clusters_with_a_warning():
    # 3 fast cores per cluster, 2 per node, 3 nodes: the third node must take one core from each cluster.
    speeds = {0: 3, 1: 3, 2: 3, 10: 3, 11: 3, 12: 3}
    cl = {c: c // 10 for c in speeds}
    cores, _, warns = assign_cores(3, 2, speeds, reserve=0, clusters=cl)
    assert len(cores) == 3 and any("span CPU clusters" in w for w in warns)


def test_too_many_cores_fails():
    with pytest.raises(SystemExit):
        assign_cores(11, 2, GB10, reserve=0)


def test_explicit_cpus_respected():
    cores, _, _ = assign_cores(2, 2, GB10, reserve=0, explicit=[12, 13, 14, 15])
    assert cores == [[12, 13], [14, 15]]


def test_compose_is_valid_and_complete(tmp_path):
    doc = yaml.safe_load(compose_yaml(tmp_path / "hybrid_N2", [[0, 1], [2, 3]], 8100))
    n1 = doc["services"]["node1"]
    assert n1["environment"]["NODE_ID"] == "1"
    assert n1["cpuset"] == "2,3"
    assert n1["restart"] == "no" and "NET_ADMIN" in n1["cap_add"]
    assert n1["ports"] == ["8101:8000"]
    assert n1["volumes"][0].endswith(":/layout:ro")


def test_netem_command():
    base = ["tc", "qdisc", "replace", "dev", "eth0", "root", "netem"]
    assert netem_args(5, 1) == base + ["delay", "5ms", "1ms"]
    assert netem_args(1.5) == base + ["delay", "1.5ms"]
    assert netem_args(1, 0.5, 1) == base + ["delay", "1ms", "0.5ms", "loss", "1%"]
    assert netem_args(loss_pct=0.5) == base + ["loss", "0.5%"]
