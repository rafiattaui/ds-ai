"""Metrics for a scenario run, computed from the raw per-query log (never during the run).

    uv run python analysis/scenario_report.py results/scenarios/kill2_N4/full/<timestamp>/run.jsonl
    uv run python analysis/scenario_report.py <run1.jsonl> <run2.jsonl>   # combine runs of the same scenario
                                                                          # (e.g. layouts rerun separately)

Per layout and phase:
    recall@k vs the exact ground truth, 10th-percentile and worst topic recall, gold-abstract hit,
    p50 / p99 latency, shards and nodes contacted per query, degraded and lost shards per query.
The FAILED phase is computed per set of dead nodes, then averaged over sets (same as sim Q3). The simulation
is then re-run on exactly the same failure sets, so real and simulated numbers compare one to one.
Writes summary.json next to the run file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from prep.config import data_dir, load_config  # noqa: E402
from prep.data import NO_TOPIC, OTHER_TOPIC  # noqa: E402

BACKGROUND = {NO_TOPIC, OTHER_TOPIC}


def load_run(path: Path) -> tuple[dict, pd.DataFrame, list[dict]]:
    header, queries, events = None, [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec["type"] == "header":
            header = rec
        elif rec["type"] == "query":
            queries.append(rec)
        elif rec["type"] == "event":
            events.append(rec)
    df = pd.DataFrame(queries)
    df["kill_set"] = df["kill_set"].apply(tuple)
    return header, df, events


def per_query_metrics(df: pd.DataFrame, truth: np.ndarray, chunk_doc: np.ndarray, gold: np.ndarray, k: int):
    rec, hit = [], []
    for q, ids in zip(df["q"], df["ids"]):
        ids = np.asarray(ids, dtype=np.int64)
        rec.append(np.isin(truth[q, :k], ids).mean())
        hit.append(bool(len(ids)) and bool((chunk_doc[ids] == gold[q]).any()))
    df = df.copy()
    df["recall"], df["gold_hit"] = rec, hit
    return df


def group_stats(g: pd.DataFrame, topics: np.ndarray) -> dict:
    t = topics[g["q"].to_numpy()]
    per_topic = g.assign(topic=t)[~np.isin(t, list(BACKGROUND))].groupby("topic")["recall"].mean()
    return {
        "recall": g["recall"].mean(), "topic_p10": float(np.percentile(per_topic, 10)),
        "topic_worst": float(per_topic.min()), "gold_hit": g["gold_hit"].mean(),
        "p50_ms": float(g["latency_ms"].median()), "p99_ms": float(g["latency_ms"].quantile(0.99)),
        "shards": float((g["shards_full"] + g["shards_degraded"]).mean()),
        "degraded": float(g["shards_degraded"].mean()), "lost": float(g["shards_lost"].mean()),
        "nodes": float(g["nodes_contacted"].mean()), "retried": float(g["retried"].mean()), "n": len(g),
    }


def sim_key(layout: dict) -> str | None:
    """Name of the matching layout in sim Q3's build_layouts, from a manifest's `layout` block."""
    if layout["placement"] == "hash":
        return "hash"
    prefix = "hyb_" if layout["backup"] == "striped" else "sem_"
    key = prefix + layout["allocator"]
    return key if key in {"sem_uniform", "sem_popularity", "sem_irreplaceability", "sem_smart",
                          "hyb_uniform", "hyb_smart"} else None


def simulate_same_sets(cfg: dict, data: Path, sc: dict, sets_by_layout: dict) -> dict:
    """Re-run sim Q3's model (exact search inside shards) on EXACTLY the failure sets this run used, so real
    and simulated results compare one to one (also when only a sample of sets was run)."""
    from prep.sharding import load_or_build
    from sim import common
    from sim.q2_value import shard_values
    from sim.q3_failures import alive, build_layouts, topic_recall

    corpus = common.load(data)
    t = corpus.test
    weights = np.full(len(t.truth), 1.0 / len(t.truth))  # scenario traffic: every test question once
    N, cache, out = sc["nodes"], {}, {}
    for layout, sets in sets_by_layout.items():
        man = json.loads((data / "configs" / f"{layout}_N{N}" / "manifest.json").read_text(encoding="utf-8"))
        L, key = man["layout"], sim_key(man["layout"])
        if key is None:
            continue
        ck = (L["shards"], L["budget_vectors"], L.get("zipf", 0.0), L.get("p", 0.1), L.get("beta", 0.0))
        if ck not in cache:
            sem = load_or_build(data, corpus.vectors, "semantic", L["shards"], cfg)
            hsh = load_or_build(data, corpus.vectors, "hash", L["shards"], cfg)
            order, truth_sh = sem.route_order(corpus.warmup.vectors), sem.assign[corpus.warmup.truth]
            m = L.get("measure_m") or common.smallest_m(order, truth_sh, cfg["sim"]["recall_target"])
            w, u, _, _ = shard_values(order, truth_sh, m, common.zipf_weights(corpus.warmup.topic, ck[2],
                                                                                cfg["seed"], corpus.topics))
            cache[ck] = build_layouts(corpus, sem, hsh, m, w, u, sem.sizes, hsh.sizes, N, ck[1],
                                      {"p": ck[3], "beta": ck[4]}, cfg["seed"])
        lay = cache[ck][key]
        same = [list(ns) for ns in lay["placement"].nodes] == [s["copies"] for s in man["shards"]]

        def recall_for(dead):
            sh = lay["shards"]
            av, chunk_alive, degraded = alive(lay, dead, N)
            mask = common.contacted(lay["order"], lay["m"] or sh.S, av)
            if degraded is not None and degraded.any():
                mask = common.contacted(lay["order"], lay["m"] + (mask & degraded[None, :]).sum(axis=1), av)
            return common.recall(mask, sh.assign[t.truth], None if chunk_alive is None else chunk_alive[t.truth])

        healthy = recall_for(()).mean()
        loss, p10, worst = [], [], []
        for ks in sets:
            r = recall_for(ks)
            wst, p = topic_recall(r, weights, t.topic)
            loss.append(healthy - r.mean())
            p10.append(p)
            worst.append(wst)
        out[layout] = {"loss": float(np.mean(loss)), "topic_p10": float(np.mean(p10)),
                       "topic_worst": float(np.mean(worst)), "placement_matches": same, "n_sets": len(sets)}
    return out


def load_runs(run_files: list[Path]) -> tuple[dict, pd.DataFrame, list[dict]]:
    """Combine runs of one scenario. Each layout must come from exactly one run (no silent mixing)."""
    header, frames, events = None, [], []
    for f in run_files:
        h, df, ev = load_run(f)
        if header is None:
            header = h
        elif h["scenario"]["name"] != header["scenario"]["name"]:
            raise SystemExit(f"{f}: scenario {h['scenario']['name']!r}, expected {header['scenario']['name']!r}")
        seen = {L for fr in frames for L in fr["layout"].unique()}
        clash = seen & set(df["layout"].unique())
        if clash:
            raise SystemExit(f"{f}: layouts {sorted(clash)} already come from an earlier run file")
        frames.append(df)
        events += ev
    return header, pd.concat(frames, ignore_index=True), events


def report(run_files, config: str = "sim/config.yaml", subsample: int | None = None) -> dict:
    run_files = [Path(f) for f in (run_files if isinstance(run_files, (list, tuple)) else [run_files])]
    run_file = run_files[-1]
    header, df, events = load_runs(run_files)
    sc = header["scenario"]
    cfg = load_config(config, subsample)
    data = data_dir(cfg)
    k = sc["k"]
    truth = np.load(data / "ground_truth.npy")
    chunk_doc = pd.read_parquet(data / "chunks.parquet", columns=["doc_id"])["doc_id"].to_numpy()
    test = pd.read_parquet(data / "test.parquet", columns=["gold_doc", "topic"])
    df = per_query_metrics(df, truth, chunk_doc, test["gold_doc"].to_numpy(), k)
    topics = test["topic"].to_numpy()

    summary = {}
    for layout, g in df.groupby("layout", sort=False):
        healthy = group_stats(g[g["phase"] == "healthy"], topics)
        sets = [group_stats(gs, topics) for _, gs in g[g["phase"] == "failed"].groupby("kill_set")]
        failed = {key: float(np.mean([s[key] for s in sets])) for key in sets[0]} if sets else {}
        if sets:
            failed["recall_min_set"] = float(min(s["recall"] for s in sets))
            failed["n_sets"] = len(sets)
        det = [e["detect_s"] for e in events if e["layout"] == layout and e["event"] == "killed"]
        summary[layout] = {"healthy": healthy, "failed": failed, "detect_s_mean": float(np.mean(det)) if det else None}

    sets_by_layout = {L: sorted(set(g.loc[g["phase"] == "failed", "kill_set"])) for L, g in df.groupby("layout")}
    sim = simulate_same_sets(cfg, data, sc, sets_by_layout) if any(sets_by_layout.values()) else {}
    _print(summary, sim, sc)
    (run_file.parent / "summary.json").write_text(json.dumps({"scenario": sc["name"], "summary": summary,
                                                             "simulated_same_sets": sim},
                                                            indent=2, default=float), encoding="utf-8")
    return summary


def _print(summary: dict, sim: dict, sc: dict) -> None:
    kd, N = sc["failures"]["kill"], sc["nodes"]
    print(f"\n{sc['name']}: {N} nodes, {kd} killed at once (mean over every set of dead nodes)")
    print(f"{'layout':<9} {'phase':<8} {'recall':>7} {'loss':>6} {'topic10':>8} {'worst':>6} {'gold':>6} "
          f"{'p50ms':>6} {'p99ms':>6} {'shards':>6} {'degr':>5} {'lost':>5} {'nodes':>5} {'retry':>5}")
    for L, s in summary.items():
        h, f = s["healthy"], s["failed"]
        for phase, x in (("healthy", h), ("failed", f)):
            if not x:
                continue
            loss = h["recall"] - x["recall"] if phase == "failed" else 0.0
            print(f"{L:<9} {phase:<8} {x['recall']:>7.4f} {loss:>6.3f} {x['topic_p10']:>8.3f} {x['topic_worst']:>6.3f} "
                  f"{x['gold_hit']:>6.3f} {x['p50_ms']:>6.1f} {x['p99_ms']:>6.1f} {x['shards']:>6.1f} "
                  f"{x['degraded']:>5.2f} {x['lost']:>5.2f} {x['nodes']:>5.1f} {x['retried']:>5.2f}")
        if s["detect_s_mean"] is not None:
            print(f"{'':<9} failure detected after {s['detect_s_mean']:.2f}s on average")
    if sim:
        print(f"\nReal vs simulated (sim Q3 model, exact search) on the SAME failure sets:")
        print(f"{'layout':<9} {'loss real/sim':>15} {'topic10 real/sim':>18} {'worst real/sim':>16}  sets")
        for L, r in sim.items():
            f = summary[L]["failed"]
            real_loss = summary[L]["healthy"]["recall"] - f["recall"]
            flag = "" if r["placement_matches"] else "  (WARNING: simulated placement differs from the export)"
            print(f"{L:<9} {real_loss:>7.3f}/{r['loss']:<7.3f} {f['topic_p10']:>9.3f}/{r['topic_p10']:<8.3f} "
                  f"{f['topic_worst']:>8.3f}/{r['topic_worst']:<7.3f} {r['n_sets']:>4}{flag}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_files", nargs="+")
    ap.add_argument("--config", default="sim/config.yaml")
    ap.add_argument("--subsample", type=int, default=None)
    a = ap.parse_args()
    report([Path(f) for f in a.run_files], a.config, a.subsample)
