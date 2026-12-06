"""Export a layout for the real system: allocation, placement, HNSW index files and manifest.json.

    uv run python -m prep.export --config sim/config.yaml --layout experiments/layouts/hybrid.yaml
    uv run python -m prep.export --config sim/config.yaml --layout experiments/layouts/hash.yaml --nodes 8
    ... --verify            # also search the built indexes in-process and report recall (no network)

Output: data/<run>/configs/<layout>_N<nodes>/
    manifest.json           what every node loads and what the router routes on (see write_manifest)
    centroids.npy           semantic layouts only
    shards/s<id>.faiss      one HNSW index per shard; every full copy of the shard loads this file
    pieces/s<id>_n<node>.faiss   striped backup piece of shard <id> stored on <node> (hybrid only)

All nodes run on one machine, so copies of a shard share one file on a mounted volume; the manifest
still records which node holds which copy, and storage is accounted per logical copy.

Allocation reuses the simulation's measurements: w_s / u_s on the WARM-UP set at fan-out m, so the
exported layout is exactly the one Q3 evaluated (same shards, same allocator, same placement).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from prep import allocator, indexes
from prep.config import data_dir, load_config, run_header
from prep.placement import place, place_hybrid
from prep.sharding import Shards, load_or_build
from sim import common
from sim.q2_value import shard_values


def load_layout(path: str | Path, nodes: int | None) -> dict:
    lay = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if nodes is not None:
        lay["nodes"] = nodes
    lay.setdefault("name", Path(path).stem)
    L = lay["layout"]
    if L["placement"] == "hash" and L["backup"] != "replica":
        raise ValueError("hash placement only supports backup: replica")
    if L["backup"] not in ("replica", "striped"):
        raise ValueError("backup must be replica or striped")
    return lay


def allocate(lay: dict, sh: Shards, corpus, cfg: dict) -> dict:
    """Copies per shard, plus the w/u measurements behind them (semantic layouts)."""
    L, N, seed = lay["layout"], lay["nodes"], cfg["seed"]
    sizes = sh.sizes
    B = allocator.budget_from_factor(sizes, L["budget_vectors"])
    out = {"budget": B}
    if L["placement"] == "hash":
        out["w"] = np.full(sh.S, 1.0 / sh.S)
        out["r"] = allocator.allocate(sizes, B, mode="uniform", r_max=N, seed=seed)
        out["m"] = sh.S
        return out

    order = sh.route_order(corpus.warmup.vectors)
    truth_sh = sh.assign[corpus.warmup.truth]
    m = L.get("measure_m") or common.smallest_m(order, truth_sh, cfg["sim"]["recall_target"])
    weights = common.zipf_weights(corpus.warmup.topic, L.get("zipf", 0.0), seed, corpus.topics)
    w, u, _, _ = shard_values(order, truth_sh, m, weights)
    # Striped backups allow r up to N+1 (N-1 pieces never sit on the home; full copies r-1 <= N).
    r_max = N if L["backup"] == "replica" else N + 1
    # r_min = 2 with a striped backup gives every shard a backup first; budget above that buys extra full
    # replicas of the shards with the best gain per vector (beta > 0 favours hot shards: load relief).
    out.update(m=m, w=w, u=u, r=allocator.allocate(
        sizes, B, mode=L["allocator"], w=w, u=u, p=L.get("p", 0.1), beta=L.get("beta", 0.0),
        r_min=L.get("r_min", 1), r_max=r_max, seed=seed))
    return out


def build_files(out: Path, vectors: np.ndarray, sh: Shards, copies: list[list[int]], stripe: np.ndarray | None,
                hnsw: dict) -> dict:
    """Write shard and piece indexes. Returns {shard: [{"node", "file", "size"}...]} for pieces."""
    pieces: dict[int, list[dict]] = {}
    for s in range(sh.S):
        ids = np.flatnonzero(sh.assign == s)
        idx = indexes.build(vectors[ids], ids, hnsw["M"], hnsw["ef_construction"], hnsw["ef_search"])
        indexes.save(idx, out / "shards" / f"s{s:03d}.faiss")
        backed = stripe is not None and len(ids) > 0 and stripe[ids[0]] >= 0
        if backed:
            pieces[s] = []
            for node in sorted(set(stripe[ids].tolist())):
                pid = ids[stripe[ids] == node]
                f = f"pieces/s{s:03d}_n{node}.faiss"
                indexes.save(indexes.build(vectors[pid], pid, hnsw["M"], hnsw["ef_construction"],
                                           hnsw["ef_search"]), out / f)
                pieces[s].append({"node": int(node), "file": f, "size": int(len(pid))})
        print(f"  shard {s:3d}: {len(ids):6d} vectors, copies on {copies[s]}, "
              f"{len(pieces.get(s, []))} backup pieces")
    return pieces


def write_manifest(out: Path, lay: dict, cfg: dict, sh: Shards, alloc: dict, pl, pieces: dict, dim: int) -> dict:
    """manifest.json: the single source of truth for nodes (what to load) and the router (where to route)."""
    N, sizes = lay["nodes"], sh.sizes
    shards = []
    for s in range(sh.S):
        shards.append({
            "id": s,
            "size": int(sizes[s]),
            "file": f"shards/s{s:03d}.faiss",
            "copies": [int(n) for n in pl.nodes[s]],  # full copies; first = primary/home
            "pieces": pieces.get(s, []),  # striped backup, never on the home node
            "w": float(alloc["w"][s]),
            "u": float(alloc["u"][s]) if "u" in alloc else None,
        })
    nodes = [{"id": n,
              "shards": [s["id"] for s in shards if n in s["copies"]],
              "pieces": [{"shard": s["id"], "file": p["file"]} for s in shards for p in s["pieces"] if p["node"] == n]}
             for n in range(N)]
    stored = int(sum(len(s["copies"]) * s["size"] + sum(p["size"] for p in s["pieces"]) for s in shards))
    manifest = {
        "name": out.name,
        "layout": lay["layout"],
        "nodes_count": N,
        "dim": int(dim),
        "metric": "inner_product",
        "hnsw": lay["hnsw"],
        "routing": "all" if lay["layout"]["placement"] == "hash" else "centroids",
        "centroids": None if sh.centroids is None else "centroids.npy",
        "fanout_m": int(alloc["m"]),
        "shards": shards,
        "nodes": nodes,
        "stats": {
            "corpus_vectors": int(sizes.sum()),
            "budget_vectors": int(alloc["budget"]),
            "stored_vectors": stored,
            "storage_factor": stored / int(sizes.sum()),
            "load_imbalance": pl.imbalance(),
            "backed_shards": sum(1 for s in shards if s["pieces"]),
            "full_copies": sum(len(s["copies"]) for s in shards),
        },
        "built": run_header(cfg, "export", layout_file=lay),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return manifest


def verify(out: Path, manifest: dict, corpus, k: int, from_pieces: bool) -> dict:
    """Route the TEST queries and search the built HNSW indexes in-process (no network).
    Healthy: every contacted shard answered by its full index. from_pieces: backed shards answered by
    merging their backup pieces instead (what the degraded-shard path will do)."""
    ef = manifest["hnsw"]["ef_search"]
    shards = manifest["shards"]
    q = corpus.test.vectors
    if manifest["routing"] == "all":
        contacted = np.ones((len(q), len(shards)), bool)
    else:
        cents = np.load(out / "centroids.npy")
        order = np.argsort(-(q @ cents.T), axis=1, kind="stable")
        contacted = common.contacted(order, manifest["fanout_m"])

    per_q_s = [[] for _ in range(len(q))]
    per_q_i = [[] for _ in range(len(q))]
    for s in shards:
        rows = np.flatnonzero(contacted[:, s["id"]])
        if not len(rows):
            continue
        files = [p["file"] for p in s["pieces"]] if from_pieces and s["pieces"] else [s["file"]]
        for f in files:
            D, I = indexes.search(indexes.load(out / f, ef), q[rows], k)
            for j, r in enumerate(rows):
                per_q_s[r].append(D[j])
                per_q_i[r].append(I[j])

    truth, gold, chunk_doc = corpus.test.truth[:, :k], corpus.test.gold_doc, corpus.chunk_doc
    rec, hit = np.zeros(len(q)), np.zeros(len(q), bool)
    for r in range(len(q)):
        _, ids = indexes.merge_topk(per_q_s[r], per_q_i[r], k)
        rec[r] = np.isin(truth[r], ids).mean()
        hit[r] = (chunk_doc[ids] == gold[r]).any() if len(ids) else False
    return {"mode": "pieces" if from_pieces else "healthy", "recall@k": float(rec.mean()),
            "gold_hit@k": float(hit.mean()), "shards_per_query": float(contacted.sum(1).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="sim/config.yaml (data, sharding, seeds)")
    ap.add_argument("--layout", required=True, help="experiments/layouts/<name>.yaml")
    ap.add_argument("--nodes", type=int, default=None, help="override the layout's node count")
    ap.add_argument("--subsample", type=int, default=None)
    ap.add_argument("--verify", action="store_true", help="search the built indexes and report recall")
    args = ap.parse_args()

    cfg = load_config(args.config, args.subsample)
    lay = load_layout(args.layout, args.nodes)
    L, N, hnsw = lay["layout"], lay["nodes"], lay["hnsw"]
    indexes.set_threads(hnsw.get("threads"))
    data = data_dir(cfg)
    out = data / "configs" / f"{lay['name']}_N{N}"
    out.mkdir(parents=True, exist_ok=True)

    corpus = common.load(data)
    sh = load_or_build(data, corpus.vectors, L["placement"], L["shards"], cfg)
    alloc = allocate(lay, sh, corpus, cfg)
    r = alloc["r"]
    if L["backup"] == "striped":
        pl, stripe = place_hybrid(sh.assign, r, sh.sizes, N, load=alloc["w"])
    else:
        pl, stripe = place(r, sh.sizes, N, load=alloc["w"]), None
    if sh.centroids is not None:
        np.save(out / "centroids.npy", sh.centroids)

    print(f"== {out}  S={sh.S} N={N} m={alloc['m']} budget={L['budget_vectors']}x backup={L['backup']}")
    pieces = build_files(out, corpus.vectors, sh, pl.nodes, stripe, hnsw)
    man = write_manifest(out, lay, cfg, sh, alloc, pl, pieces, corpus.vectors.shape[1])
    st = man["stats"]
    print(f"storage {st['storage_factor']:.3f}x (budget {L['budget_vectors']}x), full copies {st['full_copies']}, "
          f"backed shards {st['backed_shards']}/{sh.S}, load imbalance {st['load_imbalance']:.2f}")

    if args.verify:
        k = cfg["truth"]["k"]
        results = [verify(out, man, corpus, k, from_pieces=False)]
        if L["backup"] == "striped":
            results.append(verify(out, man, corpus, k, from_pieces=True))
        for v in results:
            print(f"verify[{v['mode']:>7}] recall@{k}={v['recall@k']:.4f} gold_hit@{k}={v['gold_hit@k']:.4f} "
                  f"shards/query={v['shards_per_query']:.1f}")
        (out / "verify.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
