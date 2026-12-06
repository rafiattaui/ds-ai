"""Run a layout as a cluster of shard-node containers (Docker Compose), one container per node.

    uv run python experiments/cluster.py up     data/full/configs/hybrid_N4    # generate, start, wait healthy, verify
    uv run python experiments/cluster.py status data/full/configs/hybrid_N4
    uv run python experiments/cluster.py kill   data/full/configs/hybrid_N4 1 3   # fail nodes 1 and 3
    uv run python experiments/cluster.py revive data/full/configs/hybrid_N4 1 3
    uv run python experiments/cluster.py down   data/full/configs/hybrid_N4
    uv run python experiments/cluster.py cores                                 # show CPU core types
    uv run python experiments/cluster.py delay  data/full/configs/hybrid_N4 --ms 5 --jitter-ms 1 [--loss-pct 1] [--nodes 0]
    uv run python experiments/cluster.py clear  data/full/configs/hybrid_N4    # remove the network emulation

Options for `up`: --cores-per-node 2 (default) --cpus "0-7" (explicit core list) --reserve 2 (cores kept
free for router + load generator) --port-base 8100 --no-build --dry-run (write files only).

What it guarantees
- Every node runs the same image with the same resources: `cpuset` pins each container to its own cores.
  CPU cores are assigned fastest first, and a warning is printed if the nodes span different core types
  (the GB10 mixes performance and efficiency cores; mixed nodes would distort latency and load results).
- `restart: "no"`: a killed node stays dead until revived, so failures are real for the experiment.
- After start, each node's /held is checked against the manifest (right shards and pieces on the right node).
- `delay` emulates network distance with `tc netem` inside the chosen containers (default: all): every packet
  a node sends (its replies and heartbeat answers) is delayed by --ms +- --jitter-ms (uniform) and dropped
  with probability --loss-pct. `clear` removes it; a fresh `up` also starts without it.
- Writes experiments/generated/<layout>.yml (compose) and <layout>.endpoints.json (node URLs for the router,
  from the host and from inside the compose network). Both contain absolute paths and are gitignored.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent.parent
GENERATED = ROOT / "experiments" / "generated"
IMAGE = "ds-ai-node"
PROJECT = "dsai"


# --------------------------------------------------------------------------------------------- CPU cores


def online_cpus() -> list[int]:
    """Every CPU on the machine. Deliberately NOT this process's affinity: the scenario runner pins itself
    to the router's cores, and container placement must still see all cores."""
    f = Path("/sys/devices/system/cpu/online")
    return parse_cpus(f.read_text().strip()) if f.exists() else list(range(os.cpu_count() or 1))


def cpu_topology() -> tuple[dict[int, int], dict[int, int]]:
    """({cpu: max kHz}, {cpu: cluster id}) for every online CPU. Linux only; elsewhere 0s.
    Cores in one cluster share a cache (the GB10 has two clusters, each with 5 fast + 5 efficient cores)."""
    cpus = online_cpus()
    speeds, clusters = {}, {}
    for c in cpus:
        base = Path(f"/sys/devices/system/cpu/cpu{c}")
        f = base / "cpufreq" / "cpuinfo_max_freq"
        speeds[c] = int(f.read_text()) if f.exists() else 0
        cl = base / "topology" / "cluster_id"
        clusters[c] = int(cl.read_text()) if cl.exists() else 0
    return speeds, clusters


def parse_cpus(spec: str) -> list[int]:
    """'0-3,8,10-11' -> [0, 1, 2, 3, 8, 10, 11]"""
    out: list[int] = []
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def assign_cores(n_nodes: int, per_node: int, speeds: dict[int, int], reserve: int,
                 explicit: list[int] | None = None,
                 clusters: dict[int, int] | None = None) -> tuple[list[list[int]], list[int], list[str]]:
    """Give each node `per_node` dedicated cores: fastest core type first, and a node's cores never split
    across CPU clusters when that can be avoided. Returns (cores per node, free cores, warnings)."""
    warnings = []
    need = n_nodes * per_node
    total = len(explicit) if explicit is not None else len(speeds)
    if need > total:
        raise SystemExit(f"{n_nodes} nodes x {per_node} cores = {need} cores, only {total} available")

    if explicit is not None:
        nodes = [explicit[i * per_node:(i + 1) * per_node] for i in range(n_nodes)]
        free = explicit[need:]
    else:
        if need + reserve > total:
            warnings.append(f"only {total - need} cores left for router/loadgen (wanted {reserve})")
        clusters = clusters or {c: 0 for c in speeds}
        # Groups of identical cores (same speed, same cluster), fastest groups first.
        groups: dict[tuple[int, int], list[int]] = {}
        for c in sorted(speeds):
            groups.setdefault((-speeds[c], clusters[c]), []).append(c)
        nodes, leftovers = [], []
        for key in sorted(groups):
            g = groups[key]
            while len(nodes) < n_nodes and len(g) >= per_node:
                nodes.append(g[:per_node])
                g = g[per_node:]
            leftovers.append(g)
        free = [c for g in leftovers for c in g]
        if len(nodes) < n_nodes:  # fragments left: fill the rest fastest-first, crossing clusters
            warnings.append("some nodes' cores span CPU clusters (not enough whole groups)")
            free.sort(key=lambda c: (-speeds[c], c))
            while len(nodes) < n_nodes:
                nodes.append(free[:per_node])
                free = free[per_node:]
        free.sort(key=lambda c: (-speeds[c], c))  # router/loadgen should take the fastest free cores

    used_speeds = {speeds.get(c, 0) for cs in nodes for c in cs}
    if len(used_speeds) > 1:
        warnings.append(
            f"nodes span {len(used_speeds)} core types (max kHz {sorted(used_speeds, reverse=True)}): nodes will "
            "not be equally fast. Use fewer cores per node (e.g. --cores-per-node 1) or fewer nodes so all fit "
            "on one core type.")
    return nodes, free, warnings


# --------------------------------------------------------------------------------------------- compose file


def compose_yaml(layout_dir: Path, cores: list[list[int]], port_base: int) -> str:
    """Docker Compose for one node per manifest entry. Written by hand to keep the output readable."""
    lines = [
        f"# Generated by experiments/cluster.py for {layout_dir.name}. Do not edit; regenerate instead.",
        f"name: {PROJECT}",
        "services:",
    ]
    for i, cs in enumerate(cores):
        lines += [
            f"  node{i}:",
            f"    image: {IMAGE}",
            f"    container_name: {PROJECT}-node{i}",
            "    environment:",
            f'      NODE_ID: "{i}"',
            "      LAYOUT_DIR: /layout",
            '      FAISS_THREADS: "1"',
            "    volumes:",
            f'      - "{layout_dir.as_posix()}:/layout:ro"',
            f'    cpuset: "{",".join(map(str, cs))}"',
            "    cap_add: [NET_ADMIN]       # tc netem inside the container",
            '    restart: "no"              # a killed node stays dead until revived',
            "    ports:",
            f'      - "{port_base + i}:8000"',
            "    networks: [dsai]",
        ]
    lines += ["networks:", "  dsai: {}", ""]
    return "\n".join(lines)


def paths(layout_dir: Path) -> tuple[Path, Path]:
    return GENERATED / f"{layout_dir.name}.yml", GENERATED / f"{layout_dir.name}.endpoints.json"


def docker(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], cwd=ROOT, check=check, text=True, capture_output=True)


def compose(compose_file: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return docker("compose", "-f", str(compose_file), *args, check=check)


def get_json(url: str, timeout: float = 2.0):
    with urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


# --------------------------------------------------------------------------------------------- network (tc netem)


def netem_args(delay_ms: float = 0, jitter_ms: float = 0, loss_pct: float = 0) -> list[str]:
    """tc command for one node's outgoing traffic: fixed delay, uniform jitter, random packet loss."""
    args = ["tc", "qdisc", "replace", "dev", "eth0", "root", "netem"]
    if delay_ms or jitter_ms:
        args += ["delay", f"{delay_ms:g}ms"] + ([f"{jitter_ms:g}ms"] if jitter_ms else [])
    if loss_pct:
        args += ["loss", f"{loss_pct:g}%"]
    return args


def shape(nodes, delay_ms: float = 0, jitter_ms: float = 0, loss_pct: float = 0) -> None:
    if not (delay_ms or jitter_ms or loss_pct):
        clear(nodes)
        return
    for i in nodes:
        r = docker("exec", f"{PROJECT}-node{i}", *netem_args(delay_ms, jitter_ms, loss_pct), check=False)
        if r.returncode:
            raise SystemExit(f"tc netem failed on node{i}: {r.stderr.strip()} "
                             "(the image needs iproute2 and the container NET_ADMIN; rebuild with `up`)")


def clear(nodes) -> None:
    for i in nodes:  # fails harmlessly when no netem is installed
        docker("exec", f"{PROJECT}-node{i}", "tc", "qdisc", "del", "dev", "eth0", "root", check=False)


def netem_state(i: int) -> str:
    out = docker("exec", f"{PROJECT}-node{i}", "tc", "qdisc", "show", "dev", "eth0", check=False).stdout
    line = next((ln for ln in out.splitlines() if "netem" in ln), "")
    return line.split("netem", 1)[1].split("seed")[0].strip() if line else ""


# --------------------------------------------------------------------------------------------- commands


def load_manifest(layout_dir: Path) -> dict:
    return json.loads((layout_dir / "manifest.json").read_text(encoding="utf-8"))


def cmd_up(a) -> None:
    layout_dir = Path(a.layout).resolve()
    man = load_manifest(layout_dir)
    N = man["nodes_count"]
    speeds, clusters = cpu_topology()
    cores, free, warns = assign_cores(N, a.cores_per_node, speeds, a.reserve,
                                      parse_cpus(a.cpus) if a.cpus else None, clusters)
    for w in warns:
        print(f"WARNING: {w}")

    GENERATED.mkdir(parents=True, exist_ok=True)
    cfile, efile = paths(layout_dir)
    cfile.write_text(compose_yaml(layout_dir, cores, a.port_base), encoding="utf-8")
    endpoints = {
        "layout": str(layout_dir),
        "host": [f"http://127.0.0.1:{a.port_base + i}" for i in range(N)],
        "network": [f"http://{PROJECT}-node{i}:8000" for i in range(N)],
        "cores": cores,
        "free_cores": free,
        "core_speeds_khz": {str(c): speeds.get(c, 0) for c in sorted({c for cs in cores for c in cs})},
    }
    efile.write_text(json.dumps(endpoints, indent=2), encoding="utf-8")
    if a.dry_run:
        print(f"dry run: cores per node {cores}, free {free or 'none'}\ncompose: {cfile}\nendpoints: {efile}")
        return

    if not a.no_build:
        print(f"building image {IMAGE} ...")
        docker("build", "-f", "node/Dockerfile", "-t", IMAGE, ".")
    compose(cfile, "down", "--remove-orphans", check=False)
    compose(cfile, "up", "-d")
    print(f"started {N} nodes for {layout_dir.name}; cores per node: {cores}; free: {free or 'none'}")
    wait_and_verify(man, endpoints["host"], a.timeout)
    print(f"compose: {cfile}\nendpoints: {efile}")


def wait_and_verify(man: dict, urls: list[str], timeout: float) -> None:
    """Wait for every /health, then check each node holds exactly what the manifest assigns it."""
    deadline = time.time() + timeout
    pending = set(range(len(urls)))
    while pending and time.time() < deadline:
        for i in sorted(pending):
            try:
                if get_json(f"{urls[i]}/health")["status"] == "ok":
                    pending.discard(i)
            except (URLError, OSError, ValueError):
                pass
        time.sleep(0.5)
    if pending:
        raise SystemExit(f"nodes not healthy after {timeout:.0f}s: {sorted(pending)} (see `docker logs {PROJECT}-node<i>`)")

    ok = True
    for i, url in enumerate(urls):
        held = get_json(f"{url}/held")
        want_s = sorted(man["nodes"][i]["shards"])
        want_p = sorted(p["shard"] for p in man["nodes"][i]["pieces"])
        match = held["shards"] == want_s and held["pieces"] == want_p
        ok &= match
        print(f"  node{i}: {len(held['shards'])} shards, {len(held['pieces'])} pieces  {'OK' if match else 'MISMATCH'}")
    if not ok:
        raise SystemExit("node holdings do not match the manifest")


def cmd_status(a) -> None:
    layout_dir = Path(a.layout).resolve()
    _, efile = paths(layout_dir)
    if not efile.exists():
        raise SystemExit("no cluster generated for this layout; run `up` first")
    eps = json.loads(efile.read_text(encoding="utf-8"))
    for i, url in enumerate(eps["host"]):
        state = docker("inspect", "-f", "{{.State.Status}}", f"{PROJECT}-node{i}", check=False).stdout.strip() or "absent"
        try:
            h = get_json(f"{url}/health", timeout=1.0)
            st = get_json(f"{url}/stats", timeout=1.0)
            net = netem_state(i)
            print(f"  node{i}: container={state:<8} health=ok  shards={h['shards']} pieces={h['pieces']} "
                  f"requests={st['total_requests']} cores={eps['cores'][i]}" + (f"  netem: {net}" if net else ""))
        except (URLError, OSError, ValueError):
            print(f"  node{i}: container={state:<8} health=DOWN")


def cmd_kill(a) -> None:
    for i in a.nodes:
        docker("kill", f"{PROJECT}-node{i}", check=False)
        print(f"killed node{i}")


def cmd_revive(a) -> None:
    for i in a.nodes:
        docker("start", f"{PROJECT}-node{i}")
        print(f"started node{i} (reloads its manifest assignment)")


def _nodes_or_all(a) -> list[int]:
    return a.nodes or list(range(load_manifest(Path(a.layout).resolve())["nodes_count"]))


def cmd_delay(a) -> None:
    nodes = _nodes_or_all(a)
    shape(nodes, a.ms, a.jitter_ms, a.loss_pct)
    print(f"nodes {nodes}: delay {a.ms:g} ms +- {a.jitter_ms:g} ms, loss {a.loss_pct:g}%")


def cmd_clear(a) -> None:
    nodes = _nodes_or_all(a)
    clear(nodes)
    print(f"nodes {nodes}: network emulation removed")


def cmd_down(a) -> None:
    cfile, _ = paths(Path(a.layout).resolve())
    if cfile.exists():
        compose(cfile, "down", "--remove-orphans")
    print("stopped")


def cmd_cores(_a) -> None:
    speeds, clusters = cpu_topology()
    groups: dict[tuple[int, int], list[int]] = {}
    for c in sorted(speeds):
        groups.setdefault((speeds[c], clusters[c]), []).append(c)
    for (s, cl) in sorted(groups, key=lambda k: (-k[0], k[1])):
        g = groups[(s, cl)]
        speed = f"max {s / 1e6:.2f} GHz" if s else "unknown speed"
        print(f"  {speed}, cluster {cl}: {len(g)} cores {g}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("up")
    up.add_argument("layout")
    up.add_argument("--cores-per-node", type=int, default=2)
    up.add_argument("--cpus", default=None, help="explicit core list for the nodes, e.g. '0-7'")
    up.add_argument("--reserve", type=int, default=2, help="cores to keep free for router + load generator")
    up.add_argument("--port-base", type=int, default=8100)
    up.add_argument("--timeout", type=float, default=120)
    up.add_argument("--no-build", action="store_true")
    up.add_argument("--dry-run", action="store_true", help="only write the compose and endpoints files")
    for name in ("status", "down"):
        sub.add_parser(name).add_argument("layout")
    for name in ("kill", "revive"):
        p = sub.add_parser(name)
        p.add_argument("layout")
        p.add_argument("nodes", type=int, nargs="+")
    sub.add_parser("cores")
    d = sub.add_parser("delay", help="tc netem on the nodes' outgoing traffic")
    d.add_argument("layout")
    d.add_argument("--ms", type=float, default=0.0, help="fixed delay per packet")
    d.add_argument("--jitter-ms", type=float, default=0.0, help="+- uniform jitter")
    d.add_argument("--loss-pct", type=float, default=0.0, help="packet loss, percent")
    d.add_argument("--nodes", type=int, nargs="*", default=None, help="default: every node")
    c = sub.add_parser("clear", help="remove the network emulation")
    c.add_argument("layout")
    c.add_argument("--nodes", type=int, nargs="*", default=None)
    a = ap.parse_args(argv)
    {"up": cmd_up, "status": cmd_status, "kill": cmd_kill, "revive": cmd_revive, "down": cmd_down,
     "cores": cmd_cores, "delay": cmd_delay, "clear": cmd_clear}[a.cmd](a)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        sys.exit(f"docker failed: {' '.join(e.cmd)}\n{e.stderr}")
