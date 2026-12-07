"""Metrics for a scenario run, computed from the raw per-query log (never during the run).

    uv run python analysis/scenario_report.py results/scenarios/kill2_N4/full/<timestamp>/run.jsonl
    uv run python analysis/scenario_report.py <run1.jsonl> <run2.jsonl>   # combine runs of the same scenario
                                                                          # (e.g. layouts rerun separately)

Kill-set scenarios, per layout and phase: recall@k vs the exact ground truth, 10th-percentile and worst topic
recall, gold-abstract hit, p50 / p99 latency, shards and nodes per query, degraded / lost shards, hedges.
The FAILED phase is computed per set of dead nodes, then averaged over sets (same as sim Q3). The simulation
is then re-run on exactly the same failure sets, from each layout's exported manifest and weighted by the
traffic actually sent, so real and simulated numbers compare one to one.

Sequential scenarios (self-healing), per layout averaged over sequences: the same metrics in time windows
(healthy, after the 1st failure before / after healing finished, after the 2nd failure), plus detection
time, healing time, shards rebuilt, data moved and data lost.

Node-count sweeps (`nodes: [2, 4, ...]`): the kill-set report for every N, then a summary across N (healthy
latency and throughput, loss and topic recall under failure, and H3: the hybrid's topic-level gain over
semantic and the share of the gap to hash it closes, per N).

Kill-count sweeps (`kill: [1, 2, 3]`): the kill-set report for every number of dead nodes, then a summary
across them. Every kill-set report also shows the spread over failure sets (worst set, standard deviation,
share of sets losing more than BIG_LOSS): layouts with the same mean loss can differ a lot in the worst case.

Network scenarios: the same metrics per network condition, plus a p50 / p99 matrix (layout x condition).
Kill-set reports end with 95% confidence intervals (analysis/stats.py: bootstrap over the test questions,
stratified by topic) for recall, loss and the topic metrics, paired differences between layouts, and the
share of the semantic-to-hash gap the hybrid closes.
Writes summary.json next to the (last) run file.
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

from analysis import stats  # noqa: E402
from prep.config import data_dir, load_config  # noqa: E402
from prep.data import NO_TOPIC, OTHER_TOPIC  # noqa: E402

BACKGROUND = {NO_TOPIC, OTHER_TOPIC}
BIG_LOSS = 0.05  # a failure set (or sequence) "hurts" when it loses more than this much recall


# --------------------------------------------------------------------------------------------- loading


def load_run(path: Path) -> tuple[dict, pd.DataFrame, list[dict]]:
    header, queries, events = None, [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec["type"] == "header":
            header = rec
        elif rec["type"] == "query":
            queries.append(rec)
        elif rec["type"] in ("event", "heal"):
            events.append(rec)
    df = pd.DataFrame(queries)
    df["kill_set"] = df["kill_set"].apply(tuple)
    if "hedged" not in df:
        df["hedged"] = 0
    return header, df, events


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


# --------------------------------------------------------------------------------------------- metrics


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
    if g.empty:
        return {}
    t = topics[g["q"].to_numpy()]
    per_topic = g.assign(topic=t)[~np.isin(t, list(BACKGROUND))].groupby("topic")["recall"].mean()
    span = g["t"].max() - g["t"].min() if len(g) > 1 else 0.0
    return {
        "recall": g["recall"].mean(), "topic_p10": float(np.percentile(per_topic, 10)),
        "topic_worst": float(per_topic.min()), "gold_hit": g["gold_hit"].mean(),
        "p50_ms": float(g["latency_ms"].median()), "p99_ms": float(g["latency_ms"].quantile(0.99)),
        "shards": float((g["shards_full"] + g["shards_degraded"]).mean()),
        "degraded": float(g["shards_degraded"].mean()), "lost": float(g["shards_lost"].mean()),
        "nodes": float(g["nodes_contacted"].mean()), "retried": float(g["retried"].mean()),
        "hedged": float(g["hedged"].mean()), "qps": len(g) / span if span > 0 else float("nan"), "n": len(g),
    }


def mean_dicts(ds: list[dict]) -> dict:
    """Average dicts key by key, ignoring NaN (e.g. topic metrics of windows that cover too few questions)."""
    ds = [d for d in ds if d]
    if not ds:
        return {}
    out = {}
    for key in ds[0]:
        vals = np.array([d[key] for d in ds], dtype=float)
        out[key] = float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
    return out


# --------------------------------------------------------------------------------------------- simulation


def sim_layout(man: dict, data: Path, cfg: dict, corpus) -> dict:
    """The simulation's view of an EXPORTED layout: same shards, copies and backup pieces as the manifest."""
    from prep.placement import Placement, stripe_backups
    from prep.sharding import load_or_build

    L, N = man["layout"], man["nodes_count"]
    sh = load_or_build(data, corpus.vectors, L["placement"], L["shards"], cfg)
    copies = [list(s["copies"]) for s in man["shards"]]
    pl = Placement(nodes=copies, node_storage=np.zeros(N, int), node_load=np.zeros(N), relaxed=0)
    stripe, matches = None, True
    if L["backup"] == "striped":
        backed = np.array([bool(s["pieces"]) for s in man["shards"]])
        stripe = stripe_backups(sh.assign, np.array([c[0] for c in copies]), backed, N)
        for s in man["shards"]:  # sanity: recomputed pieces sit on the nodes the manifest says
            ids = np.flatnonzero(sh.assign == s["id"])
            want = sorted(p["node"] for p in s["pieces"])
            matches &= (sorted(set(stripe[ids].tolist()) - {-1}) == want) if len(ids) else True
    m = None if man["routing"] == "all" else man["fanout_m"]
    return {"shards": sh, "placement": pl, "stripe": stripe, "m": m,
            "order": sh.route_order(corpus.test.vectors), "matches": bool(matches)}


def simulate_same_sets(cfg: dict, data: Path, sc: dict, df: pd.DataFrame) -> dict:
    """Re-run sim Q3's model (exact search inside shards) on EXACTLY the failure sets and traffic this run
    used, so real and simulated results compare one to one (also when only a sample of sets was run)."""
    from sim import common
    from sim.q3_failures import alive, topic_recall

    corpus = common.load(data)
    t = corpus.test
    N, out = sc["nodes"], {}
    for layout, g in df.groupby("layout"):
        sets = sorted(set(g.loc[g["phase"] == "failed", "kill_set"]))
        if not sets:
            continue
        man = json.loads((data / "configs" / f"{layout}_N{N}" / "manifest.json").read_text(encoding="utf-8"))
        lay = sim_layout(man, data, cfg, corpus)
        counts = np.bincount(g.loc[g["phase"] == "healthy", "q"].to_numpy(), minlength=len(t.truth))
        weights = counts / counts.sum()

        def recall_for(dead):
            sh = lay["shards"]
            av, chunk_alive, degraded = alive(lay, dead, N)
            mask = common.contacted(lay["order"], lay["m"] or sh.S, av)
            if degraded is not None and degraded.any():
                mask = common.contacted(lay["order"], lay["m"] + (mask & degraded[None, :]).sum(axis=1), av)
            return common.recall(mask, sh.assign[t.truth], None if chunk_alive is None else chunk_alive[t.truth])

        asked = weights > 0  # topics are measured only over questions that were actually asked
        healthy = np.average(recall_for(()), weights=weights)
        loss, p10, worst = [], [], []
        for ks in sets:
            r = recall_for(ks)
            wst, p = topic_recall(r[asked], weights[asked], t.topic[asked])
            loss.append(healthy - np.average(r, weights=weights))
            p10.append(p)
            worst.append(wst)
        out[layout] = {"loss": float(np.mean(loss)), "topic_p10": float(np.mean(p10)),
                       "topic_worst": float(np.mean(worst)), "layout_matches": lay["matches"], "n_sets": len(sets)}
    return out


# --------------------------------------------------------------------------------------------- reports


def report(run_files, config: str = "sim/config.yaml", subsample: int | None = None) -> dict:
    run_files = [Path(f) for f in (run_files if isinstance(run_files, (list, tuple)) else [run_files])]
    header, df, events = load_runs(run_files)
    sc = header["scenario"]
    cfg = load_config(config, subsample)
    data = data_dir(cfg)
    truth = np.load(data / "ground_truth.npy")
    chunk_doc = pd.read_parquet(data / "chunks.parquet", columns=["doc_id"])["doc_id"].to_numpy()
    test = pd.read_parquet(data / "test.parquet", columns=["gold_doc", "topic"])
    df = per_query_metrics(df, truth, chunk_doc, test["gold_doc"].to_numpy(), sc["k"])
    topics = test["topic"].to_numpy()

    mode = sc["failures"].get("mode")
    if mode == "sequential":
        out = report_sequential(sc, df, events, topics)
    elif mode == "network":
        out = report_network(sc, df, topics)
    elif isinstance(sc["nodes"], list):
        out = report_scaling(sc, df, events, topics, cfg, data)
    elif isinstance(sc["failures"].get("kill"), list):
        out = report_kill_sweep(sc, df, events, topics, cfg, data)
    else:
        out = report_kills(sc, df, events, topics, cfg, data)
    (run_files[-1].parent / "summary.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out


def report_kills(sc, df, events, topics, cfg, data) -> dict:
    summary = {}
    for layout, g in df.groupby("layout", sort=False):
        healthy = group_stats(g[g["phase"] == "healthy"], topics)
        sets = [group_stats(gs, topics) for _, gs in g[g["phase"] == "failed"].groupby("kill_set")]
        failed = mean_dicts(sets)
        if sets:
            losses = np.array([healthy["recall"] - s["recall"] for s in sets])
            failed["recall_min_set"] = float(min(s["recall"] for s in sets))
            failed["n_sets"] = len(sets)
            failed["loss_max_set"] = float(losses.max())
            failed["loss_sd_sets"] = float(losses.std(ddof=1)) if len(losses) > 1 else 0.0
            failed["sets_big_loss"] = float((losses > BIG_LOSS).mean())
        det = [e["detect_s"] for e in events if e["layout"] == layout and e.get("event") == "killed" and "detect_s" in e]
        summary[layout] = {"healthy": healthy, "failed": failed, "detect_s_mean": float(np.mean(det)) if det else None}
    sim = simulate_same_sets(cfg, data, sc, df) if (df["phase"] == "failed").any() else {}

    failed_sets = df.loc[df["phase"] == "failed", "kill_set"]
    kd, N = (len(failed_sets.iloc[0]) if len(failed_sets) else 0), sc["nodes"]
    print(f"\n{sc['name']}: {N} nodes, {kd} killed at once (mean over every set of dead nodes); "
          f"runtime hedge={sc['runtime'].get('hedge')}")
    _table_header()
    for L, s in summary.items():
        for phase in ("healthy", "failed"):
            x = s[phase]
            if x:
                loss = s["healthy"]["recall"] - x["recall"] if phase == "failed" else 0.0
                _table_row(L, phase, x, loss)
        if s["detect_s_mean"] is not None:
            print(f"{'':<16} failure detected after {s['detect_s_mean']:.2f}s on average")
    if any(x["failed"] for x in summary.values()):
        print("\nSpread over failure sets (loss = healthy recall - the set's recall)")
        print(f"{'layout':<16} {'sets':>5} {'mean loss':>10} {'worst set':>10} {'SD':>7} {f'sets > {BIG_LOSS:g}':>12}")
        for L, x in summary.items():
            f = x["failed"]
            if f:
                print(f"{L:<16} {f['n_sets']:>5} {x['healthy']['recall'] - f['recall']:>10.3f} "
                      f"{f['loss_max_set']:>10.3f} {f['loss_sd_sets']:>7.3f} {f['sets_big_loss']:>12.1%}")
    if sim:
        print("\nReal vs simulated (sim Q3 model, exact search) on the SAME failure sets and traffic:")
        print(f"{'layout':<16} {'loss real/sim':>15} {'topic10 real/sim':>18} {'worst real/sim':>16}  sets")
        for L, r in sim.items():
            f = summary[L]["failed"]
            flag = "" if r["layout_matches"] else "  (WARNING: recomputed backup pieces differ from the manifest)"
            print(f"{L:<16} {summary[L]['healthy']['recall'] - f['recall']:>7.3f}/{r['loss']:<7.3f} "
                  f"{f['topic_p10']:>9.3f}/{r['topic_p10']:<8.3f} {f['topic_worst']:>8.3f}/{r['topic_worst']:<7.3f} "
                  f"{r['n_sets']:>4}{flag}")
    ci = confidence(df, topics)
    if ci:
        print_ci(ci)
    return {"scenario": sc["name"], "summary": summary, "simulated_same_sets": sim, "ci": ci}


def confidence(df: pd.DataFrame, topics: np.ndarray, col: str = "recall", n_boot: int = stats.N_BOOT) -> dict | None:
    """Bootstrap intervals for the kill-set metrics of `col` (recall here; answer correctness in rag_accuracy)."""
    if not (df["phase"] == "failed").any():
        return None
    mats = {L: stats.kill_matrices(g, col, len(topics)) for L, g in df.groupby("layout", sort=False)}
    return stats.bootstrap(mats, stats.topic_matrix(topics, BACKGROUND), stats.resample_counts(topics, n_boot))


NAN3 = (float("nan"),) * 3


def print_ci(ci: dict, what: str = "recall") -> None:
    print(f"\n{ci['level']:.0%} intervals: bootstrap over the test questions (stratified by topic, {ci['n_boot']} "
          f"resamples; failure sets are enumerated, not resampled)")
    print(f"{'layout':<16} {'healthy ' + what:>24} {'loss':>21} {'topic10':>21} {'worst':>21}")
    for L, x in ci["layouts"].items():
        print(f"{L:<16} {stats.fmt_ci(x['healthy'], '.4f'):>24} {stats.fmt_ci(x.get('loss', NAN3)):>21} "
              f"{stats.fmt_ci(x.get('topic_p10', NAN3)):>21} {stats.fmt_ci(x.get('topic_worst', NAN3)):>21}")
    print("paired differences (same questions in both layouts):")
    for pair, x in ci["pairs"].items():
        a, b = pair.split("-", 1)
        print(f"  {a + ' - ' + b:<30} loss {stats.fmt_ci(x.get('loss', NAN3), '+.3f'):<25} "
              f"topic10 {stats.fmt_ci(x.get('topic_p10', NAN3), '+.3f'):<25} "
              f"worst {stats.fmt_ci(x.get('topic_worst', NAN3), '+.3f')}")
    gc = ci.get("gap_closed")
    if gc:
        print(f"share of the semantic-to-hash gap closed by the hybrid: topic10 {stats.fmt_ci(gc['topic_p10'], pct=True)}, "
              f"worst {stats.fmt_ci(gc['topic_worst'], pct=True)}")


def report_scaling(sc, df, events, topics, cfg, data) -> dict:
    """The kill-set report at every node count, then the trends across N."""
    per_n = {}
    for N in sorted(int(n) for n in df["nodes"].unique()):
        per_n[N] = report_kills({**sc, "nodes": N}, df[df["nodes"] == N], [e for e in events if e.get("nodes") == N],
                                topics, cfg, data)
    layouts = list(dict.fromkeys(df["layout"]))

    print(f"\n{sc['name']}: scaling summary (healthy: latency and throughput; failed: mean over every set of dead "
          f"nodes, kill = {sc['failures']['kill']})")
    print(f"{'layout':<16} {'N':>2} {'dead':>4} {'p50ms':>6} {'p99ms':>6} {'qps':>6} {'nodes':>5} | "
          f"{'loss':>6} {'topic10':>8} {'worst':>6} {'gold':>6} | {'sim loss':>8} {'sim t10':>8}")
    for L in layouts:
        for N, r in per_n.items():
            s = r["summary"].get(L)
            if not s:
                continue
            h, f = s["healthy"], s["failed"]
            sim = r["simulated_same_sets"].get(L, {})
            dead = len(df.loc[(df["nodes"] == N) & (df["phase"] == "failed"), "kill_set"].iloc[0]) if f else 0
            loss = h["recall"] - f["recall"] if f else float("nan")
            print(f"{L:<16} {N:>2} {dead:>4} {h['p50_ms']:>6.1f} {h['p99_ms']:>6.1f} {_fmt(h['qps'], '.0f', 6)} "
                  f"{h['nodes']:>5.1f} | {_fmt(loss, '.3f', 6)} {_fmt(f.get('topic_p10', np.nan), '.3f', 8)} "
                  f"{_fmt(f.get('topic_worst', np.nan), '.3f', 6)} {_fmt(f.get('gold_hit', np.nan), '.3f', 6)} | "
                  f"{_fmt(sim.get('loss', np.nan), '.3f', 8)} {_fmt(sim.get('topic_p10', np.nan), '.3f', 8)}")

    trend = {}
    if {"hash", "semantic", "hybrid"} <= set(layouts):
        print("\nH3: hybrid vs semantic under failure, per N (gain = hybrid - semantic; closed = share of the "
              "semantic-to-hash gap; 95% bootstrap intervals)")
        print(f"{'N':>2} {'t10 sem':>8} {'hyb':>6} {'hash':>6} {'gain':>25} {'closed':>18} | {'worst gain':>25} "
              f"{'closed':>18}")
        for N, r in per_n.items():
            ci = r.get("ci") or {}
            pair, gap = ci.get("pairs", {}).get("hybrid-semantic"), ci.get("gap_closed")
            lay = ci.get("layouts", {})
            if not (pair and gap and "topic_p10" in pair):
                continue
            trend[N] = {"gain": {k: pair[k] for k in stats.GAP_KEYS}, "closed": gap}
            sem, hyb, hsh = (lay[L]["topic_p10"][0] for L in ("semantic", "hybrid", "hash"))
            print(f"{N:>2} {sem:>8.3f} {hyb:>6.3f} {hsh:>6.3f} {stats.fmt_ci(pair['topic_p10'], '+.3f'):>25} "
                  f"{stats.fmt_ci(gap['topic_p10'], pct=True):>18} | {stats.fmt_ci(pair['topic_worst'], '+.3f'):>25} "
                  f"{stats.fmt_ci(gap['topic_worst'], pct=True):>18}")
    return {"scenario": sc["name"], "per_nodes": {str(N): r for N, r in per_n.items()}, "h3": trend}


def report_kill_sweep(sc, df, events, topics, cfg, data) -> dict:
    """The kill-set report for every number of dead nodes (shared healthy passes), then the summary across them."""
    dead = df["kill_set"].map(len)
    counts = sorted(int(k) for k in dead[df["phase"] == "failed"].unique())
    per_k = {}
    for kd in counts:
        sub = df[(df["phase"] == "healthy") | ((df["phase"] == "failed") & (dead == kd))]
        ev = [e for e in events if len(e.get("kill_set", [])) == kd]
        per_k[kd] = report_kills(sc, sub, ev, topics, cfg, data)
    layouts = list(dict.fromkeys(df["layout"]))

    print(f"\n{sc['name']}: summary across the number of dead nodes ({sc['nodes']} nodes; loss, topic and gold "
          f"columns: mean over every set; worst set / sets > {BIG_LOSS:g}: the spread over sets)")
    print(f"{'layout':<16} {'dead':>4} {'sets':>5} {'loss':>6} {'worst set':>10} {f'sets > {BIG_LOSS:g}':>12} "
          f"{'topic10':>8} {'worst':>6} {'gold':>6} {'p50ms':>6} {'p99ms':>6} {'degr':>5} {'lost':>5} | "
          f"{'sim loss':>8}")
    for L in layouts:
        for kd, r in per_k.items():
            s = r["summary"].get(L)
            if not s or not s["failed"]:
                continue
            h, f = s["healthy"], s["failed"]
            sim = r["simulated_same_sets"].get(L, {})
            print(f"{L:<16} {kd:>4} {f['n_sets']:>5} {h['recall'] - f['recall']:>6.3f} {f['loss_max_set']:>10.3f} "
                  f"{f['sets_big_loss']:>12.1%} {_fmt(f['topic_p10'], '.3f', 8)} {_fmt(f['topic_worst'], '.3f', 6)} "
                  f"{f['gold_hit']:>6.3f} {f['p50_ms']:>6.1f} {f['p99_ms']:>6.1f} {f['degraded']:>5.2f} "
                  f"{f['lost']:>5.2f} | {_fmt(sim.get('loss', np.nan), '.3f', 8)}")
    return {"scenario": sc["name"], "per_dead": {str(kd): r for kd, r in per_k.items()}}


def _describe(c: dict) -> str:
    parts = []
    if c.get("delay_ms") or c.get("jitter_ms"):
        parts.append(f"delay {c.get('delay_ms', 0):g} +- {c.get('jitter_ms', 0):g} ms")
    if c.get("loss_pct"):
        parts.append(f"loss {c['loss_pct']:g}%")
    if parts:
        nodes = c.get("nodes", "all")
        parts.append("on every node" if nodes in (None, "all") else f"on nodes {nodes}")
    return ", ".join(parts) or "no emulation"


def report_network(sc, df, topics) -> dict:
    conds = sc["failures"]["conditions"]
    names = [c["name"] for c in conds]
    summary = {}
    for layout, g in df.groupby("layout", sort=False):
        summary[layout] = {c: group_stats(g[g["phase"] == c], topics) for c in names if (g["phase"] == c).any()}

    print(f"\n{sc['name']}: {sc['nodes']} nodes, no failures, one block of passes per network condition "
          f"(netem on the nodes' replies); runtime hedge={sc['runtime'].get('hedge')}")
    for c in conds:
        print(f"  {c['name']:<14} {_describe(c)}")
    _table_header()
    for L, s in summary.items():
        base = s.get(names[0], {}).get("recall", np.nan)
        for c, x in s.items():
            if x:
                _table_row(L, c, x, base - x["recall"])
    print(f"(loss = recall vs the '{names[0]}' condition: should be ~0, the network changes latency only)")
    print("\np50 / p99 latency, ms")
    print(f"{'layout':<16} " + " ".join(f"{c:>15}" for c in names))
    for L, s in summary.items():
        print(f"{L:<16} " + " ".join(f"{s[c]['p50_ms']:>6.1f} /{s[c]['p99_ms']:>7.1f}" if s.get(c) else f"{'-':>15}"
                                     for c in names))
    return {"scenario": sc["name"], "summary": summary}


MIN_COVERAGE = 0.9  # topic metrics need a window that asked (almost) every test question


def report_sequential(sc, df, events, topics) -> dict:
    """Windows per sequence: healthy | after 1st failure, before healing done | after healing done |
    after 2nd failure (first 2 s skipped as the detection transient). Averaged over sequences.

    Continuous traffic means a short window asks only some of the questions, so (1) loss is measured per
    question against that question's own healthy recall, and (2) topic metrics are shown only for windows
    covering at least MIN_COVERAGE of the test questions (otherwise different windows compare different
    topics)."""
    summary = {}
    n_test = len(topics)
    for layout, g in df.groupby("layout", sort=False):
        windows: dict[str, list[dict]] = {}
        heal_rows = []
        base = g[g["phase"] == "healthy"].groupby("q")["recall"].mean()
        base_mean = float(base.mean()) if len(base) else float("nan")

        def window_stats(rows):
            st = group_stats(rows, topics)
            if not st:
                return st
            st["loss"] = float((rows["q"].map(base).fillna(base_mean) - rows["recall"]).mean())
            st["coverage"] = rows["q"].nunique() / n_test
            if st["coverage"] < MIN_COVERAGE:
                st["topic_p10"] = st["topic_worst"] = float("nan")
            return st

        for seq, gs in g.groupby("seq"):
            ev = [e for e in events if e["layout"] == layout and e.get("seq") == seq]
            kills = sorted((e for e in ev if e.get("event") == "killed"), key=lambda e: e["order"])
            done = [e for e in ev if e["type"] == "heal" and e["event"] == "heal_done"]
            starts = [e for e in ev if e["type"] == "heal" and e["event"] == "heal_start"]
            rebuilt = [e for e in ev if e["type"] == "heal" and e["event"] == "shard_rebuilt"]
            t1 = kills[0]["t"] if kills else None
            heal_done_t = min((e["t"] for e in done), default=None)

            def add(name, rows):
                windows.setdefault(name, []).append(window_stats(rows))

            add("healthy", gs[gs["phase"] == "healthy"])
            a1 = gs[gs["phase"] == "after_kill1"]
            if heal_done_t is not None:
                add("1 dead, healing", a1[a1["t"] < heal_done_t])
                add("1 dead, healed", a1[a1["t"] >= heal_done_t + 1.0])
            elif sc["runtime"].get("self_healing"):  # the next failure (or the end) came before healing was done
                add("1 dead, healing", a1)
            else:
                add("1 dead (no healing)", a1[a1["t"] >= t1 + 2.0] if t1 else a1)
            if len(kills) > 1:
                a2 = gs[gs["phase"] == "after_kill2"]
                add("2 dead", a2[a2["t"] >= kills[1]["t"] + 2.0])
            if done:
                d = done[0]
                heal_rows.append({
                    "start_after_kill_s": (starts[0]["t"] - t1) if starts and t1 else float("nan"),
                    "copies_s": d.get("copies_s", float("nan")), "heal_s": d["seconds"], "rebuilt": d["rebuilt"], "incomplete": d["incomplete"], "lost": d["lost"],
                    "pieces_restored": d["pieces_restored"], "mb": d["mb"],
                    "max_shard_s": max((e["total_s"] for e in rebuilt), default=0.0),
                    "sources_per_shard": float(np.mean([e["sources"] for e in rebuilt])) if rebuilt else 0.0,
                })
        last = [w["loss"] for w in windows.get("2 dead", []) if w]  # one value per sequence
        spread = ({"n": len(last), "loss_mean": float(np.mean(last)), "loss_max": float(np.max(last)),
                   "loss_sd": float(np.std(last, ddof=1)) if len(last) > 1 else 0.0,
                   "seqs_big_loss": float((np.array(last) > BIG_LOSS).mean())} if last else None)
        summary[layout] = {"windows": {w: mean_dicts(v) for w, v in windows.items()},
                           "healing": mean_dicts(heal_rows) if heal_rows else None, "two_dead_spread": spread}

    print(f"\n{sc['name']}: {sc['nodes']} nodes, sequential failures {sc['failures']['sequences']}, "
          f"self_healing={sc['runtime'].get('self_healing')} (mean over sequences)")
    _table_header()
    for L, s in summary.items():
        for w, x in s["windows"].items():
            if x:
                _table_row(L, w, x, x["loss"] if w != "healthy" else 0.0)
    print(f"(loss: per question vs its own healthy recall; topic columns blank for windows covering "
          f"< {MIN_COVERAGE:.0%} of the test questions)")
    spreads = {L: s["two_dead_spread"] for L, s in summary.items() if s["two_dead_spread"]}
    if any(x["n"] > 1 for x in spreads.values()):
        print("\nAfter the 2nd failure, spread over sequences")
        print(f"{'layout':<16} {'seqs':>5} {'mean loss':>10} {'worst seq':>10} {'SD':>7} {f'seqs > {BIG_LOSS:g}':>12}")
        for L, x in spreads.items():
            print(f"{L:<16} {x['n']:>5} {x['loss_mean']:>10.3f} {x['loss_max']:>10.3f} {x['loss_sd']:>7.3f} "
                  f"{x['seqs_big_loss']:>12.1%}")
    healed = {L: s["healing"] for L, s in summary.items() if s["healing"]}
    if healed:
        print(f"\n{'layout':<16} {'starts':>7} {'copies s':>9} {'heal s':>7} {'rebuilt':>8} {'partial':>8} "
              f"{'lost':>5} {'pieces':>7} {'MB':>7} {'max shard s':>12} {'sources':>8}")
        for L, h in healed.items():
            print(f"{L:<16} {h['start_after_kill_s']:>6.1f}s {h['copies_s']:>9.2f} {h['heal_s']:>7.2f} "
                  f"{h['rebuilt']:>8.1f} {h['incomplete']:>8.1f} {h['lost']:>5.1f} {h['pieces_restored']:>7.1f} "
                  f"{h['mb']:>7.1f} {h['max_shard_s']:>12.2f} {h['sources_per_shard']:>8.1f}")
        print("(starts = healing start after the 1st kill; copies s = every lost full copy back, i.e. service "
              "restored; heal s = backups restored too; sources = nodes each lost shard was rebuilt from)")
    return {"scenario": sc["name"], "summary": summary}


def _table_header() -> None:
    print(f"{'layout':<16} {'phase':<20} {'recall':>7} {'loss':>6} {'topic10':>8} {'worst':>6} {'gold':>6} "
          f"{'p50ms':>6} {'p99ms':>6} {'qps':>6} {'shards':>6} {'degr':>5} {'lost':>5} {'nodes':>5} {'hedge':>5}")


def _fmt(v: float, spec: str, width: int) -> str:
    return f"{v:>{width}{spec}}" if np.isfinite(v) else f"{'-':>{width}}"


def _table_row(L: str, phase: str, x: dict, loss: float) -> None:
    print(f"{L:<16} {phase:<20} {x['recall']:>7.4f} {loss:>6.3f} {_fmt(x['topic_p10'], '.3f', 8)} "
          f"{_fmt(x['topic_worst'], '.3f', 6)} "
          f"{x['gold_hit']:>6.3f} {x['p50_ms']:>6.1f} {x['p99_ms']:>6.1f} {_fmt(x['qps'], '.0f', 6)} {x['shards']:>6.1f} "
          f"{x['degraded']:>5.2f} {x['lost']:>5.2f} {x['nodes']:>5.1f} {x['hedged']:>5.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_files", nargs="+")
    ap.add_argument("--config", default="sim/config.yaml")
    ap.add_argument("--subsample", type=int, default=None)
    a = ap.parse_args()
    report([Path(f) for f in a.run_files], a.config, a.subsample)
