"""Cluster helper: core assignment and compose generation (no Docker needed)."""

import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
from cluster import assign_cores, compose_yaml, parse_cpus  # noqa: E402

# GB10-like: 10 fast + 10 efficient cores.
GB10 = {c: (3_900_000 if c < 10 else 2_800_000) for c in range(20)}


def test_parse_cpus():
    assert parse_cpus("0-3,8,10-11") == [0, 1, 2, 3, 8, 10, 11]


def test_fastest_cores_first_and_disjoint():
    cores, free, warns = assign_cores(4, 2, GB10, reserve=2)
    flat = [c for cs in cores for c in cs]
    assert len(set(flat)) == 8 and all(c < 10 for c in flat)  # all on fast cores
    assert warns == [] and len(free) == 12


def test_warns_when_nodes_span_core_types():
    _, _, warns = assign_cores(8, 2, GB10, reserve=2)  # 16 cores > 10 fast ones
    assert any("core types" in w for w in warns)
    cores, _, warns = assign_cores(8, 1, GB10, reserve=2)  # 1 core each fits on fast cores
    assert warns == [] and all(c < 10 for cs in cores for c in cs)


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
