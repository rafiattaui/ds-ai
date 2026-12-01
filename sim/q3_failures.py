"""Q3: at equal storage, does value-aware allocation beat uniform under failures — including 1 node?

Layouts (all at the same budget in vectors, all placed with anti-affinity on N nodes):
    hash             (a) hash shards, uniform copies, scatter-gather to every live shard
    sem_uniform      (b) k-means shards, uniform copies, top-m routing
    sem_popularity / sem_irreplaceability / sem_smart   allocator ablation
    sem_smart_saa    smart + semantic anti-affinity                 = proposed (c)
    sem_smart_rmin2  smart with every shard >= 2 copies (budgets >= 2x only)

w_s / u_s are measured on the WARM-UP set; everything reported is measured on the TEST set. Failures
are enumerated exactly: every set of k dead nodes (C(8,4) = 70 at most). A shard is lost when all its
copies are dead; semantic queries then contact their next-closest live shards, hash loses those vectors.
Per layout: mean / min / 10th-percentile recall over failure sets, worst-topic recall, gold hit, load
imbalance, and the model-predicted loss next to the observed one.

Gate: sem_smart(_saa) beats sem_uniform at k >= 25% of nodes and is no worse at k = 1.

    uv run python -m sim.q3_failures --config sim/config.yaml [--subsample N]
"""

from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from prep import allocator
from prep.config import data_dir, load_config
from prep.placement import fallback_neighbours, place
from prep.sharding import load_or_build
from sim import common
from sim.q2_value import failure_levels, shard_values

GATE_TOL = 0.002  # recall points; smaller differences are treated as ties


def topic_recall(rec: np.ndarray, weights: np.ndarray, topics: np.ndarray) -> float:
    """Worst mean recall over real topics (background '(other)'/'(none)' excluded)."""
    worst = 1.0
    for t in np.unique(topics):
        if t in common.BACKGROUND_TOPICS:
            continue
        sel = topics == t
        worst = min(worst, float(np.average(rec[sel], weights=weights[sel])))
    return worst


def evaluate(layout, test, chunk_doc, k, weights, N, kd):
    """Recall statistics over every set of kd dead nodes."""
    sh, pl, order, m = layout["shards"], layout["placement"], layout["order"], layout["m"]
    truth_sh, deep_sh = sh.assign[test.truth], sh.assign[test.deep]
    recs, worsts, golds, lost = [], [], [], []
    for dead in itertools.combinations(range(N), kd):
        av = pl.available(dead)
        mask = common.contacted(order, m if m else sh.S, av)  # hash: m=None -> every live shard
        rec = common.recall(mask, truth_sh)
        hit, _ = common.gold_hit(mask, deep_sh, test.deep, chunk_doc, test.gold_doc, k)
        recs.append(float(np.average(rec, weights=weights)))
        worsts.append(topic_recall(rec, weights, test.topic))
        golds.append(float(np.average(hit, weights=weights)))
        lost.append(int((~av).sum()))
    recs = np.array(recs)
    return {
        "recall_mean": float(recs.mean()), "recall_min": float(recs.min()),
        "recall_p10": float(np.percentile(recs, 10)), "worst_topic_mean": float(np.mean(worsts)),
        "worst_topic_min": float(np.min(worsts)), "gold_hit_mean": float(np.mean(golds)),
        "shards_lost_mean": float(np.mean(lost)), "n_failure_sets": len(recs),
    }


def build_layouts(corpus, sem, hsh, m, w, u, sizes_sem, sizes_hash, N, factor, q3, seed):
    """All layouts for one (N, budget). Returns {name: dict(shards, placement, order, m, r, w, u)}."""
    test_v = corpus.test.vectors
    sem_order, hash_order = sem.route_order(test_v), hsh.route_order(test_v)
    neigh = fallback_neighbours(sem.centroids)
    layouts = {}

    B_hash = allocator.budget_from_factor(sizes_hash, factor)
    r = allocator.allocate(sizes_hash, B_hash, mode="uniform", r_max=N, seed=seed)
    S_h = len(sizes_hash)
    layouts["hash"] = dict(shards=hsh, order=hash_order, m=None, r=r, w=np.full(S_h, 1 / S_h), u=None,
                           placement=place(r, sizes_hash, N, load=np.full(S_h, 1 / S_h)))

    B = allocator.budget_from_factor(sizes_sem, factor)
    kw = dict(w=w, u=u, p=q3["p"], beta=q3["beta"], r_max=N)
    specs = {
        "sem_uniform": (allocator.allocate(sizes_sem, B, mode="uniform", r_max=N, seed=seed), False),
        "sem_popularity": (allocator.allocate(sizes_sem, B, mode="popularity", **kw), False),
        "sem_irreplaceability": (allocator.allocate(sizes_sem, B, mode="irreplaceability", **kw), False),
        "sem_smart": (allocator.allocate(sizes_sem, B, mode="smart", **kw), False),
        "sem_smart_saa": (allocator.allocate(sizes_sem, B, mode="smart", **kw), True),
    }
    if factor >= 2:
        specs["sem_smart_rmin2"] = (allocator.allocate(sizes_sem, B, mode="smart", r_min=2, **kw), True)
    for name, (r, saa) in specs.items():
        pl = place(r, sizes_sem, N, load=w, neighbours=neigh, semantic_anti_affinity=saa)
        layouts[name] = dict(shards=sem, order=sem_order, m=m, r=r, w=w, u=u, placement=pl)
    return layouts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--subsample", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config, args.subsample)
    q3, k, seed = cfg["sim"]["q3"], cfg["truth"]["k"], cfg["seed"]
    out = data_dir(cfg)
    res = Path(cfg["sim"]["results"]) / out.name

    corpus = common.load(out)
    sem = load_or_build(out, corpus.vectors, "semantic", q3["S"], cfg)
    hsh = load_or_build(out, corpus.vectors, "hash", q3["S"], cfg)
    wu_order, wu_truth = sem.route_order(corpus.warmup.vectors), sem.assign[corpus.warmup.truth]
    m = q3["m"] or common.smallest_m(wu_order, wu_truth, cfg["sim"]["recall_target"])

    log = common.Jsonl(res / "q3_failures.jsonl", cfg, "q3_failures", data=str(out), S=q3["S"], m=m)
    rows = []
    for a in q3["zipf"]:
        w, u, _, _ = shard_values(wu_order, wu_truth, m, common.zipf_weights(corpus.warmup.topic, a, seed, corpus.topics))
        test_w = common.zipf_weights(corpus.test.topic, a, seed, corpus.topics)
        for N in q3["nodes"]:
            for factor in q3["budgets"]:
                layouts = build_layouts(corpus, sem, hsh, m, w, u, sem.sizes, hsh.sizes, N, factor, q3, seed)
                healthy = {name: evaluate(L, corpus.test, corpus.chunk_doc, k, test_w, N, 0)["recall_mean"]
                           for name, L in layouts.items()}
                for kd in failure_levels(N):
                    for name, L in layouts.items():
                        ev = evaluate(L, corpus.test, corpus.chunk_doc, k, test_w, N, kd)
                        r, sizes = L["r"], L["shards"].sizes
                        row = {
                            "zipf": a, "N": N, "budget": factor, "k_dead": kd, "layout": name,
                            "healthy_recall": healthy[name], "loss_mean": healthy[name] - ev["recall_mean"], **ev,
                            "storage": allocator.storage(r, sizes) / sizes.sum(),
                            "r_min": int(r.min()), "r_max": int(r.max()),
                            "load_imbalance": L["placement"].imbalance(), "saa_relaxed": L["placement"].relaxed,
                            "model_loss": (allocator.loss_k_failures(w, u, r, N, kd) if L["u"] is not None else None),
                        }
                        log.write(row)
                        rows.append(row)
                print(f"done zipf={a} N={N} B={factor}")
    log.close()
    _report(rows, res, q3)


def _report(rows, res: Path, q3):
    names = ["hash", "sem_uniform", "sem_popularity", "sem_irreplaceability", "sem_smart", "sem_smart_saa", "sem_smart_rmin2"]
    short = ["hash", "uni", "pop", "irr", "smart", "s+saa", "s_r2"]
    print("\nMean recall LOSS vs healthy over all failure sets (lower is better); healthy recall in last cols")
    print(f"{'zipf':>5} {'N':>2} {'B':>5} {'k':>2} " + " ".join(f"{s:>6}" for s in short) + "   gate")
    keyf = lambda r: (r["zipf"], r["N"], r["budget"], r["k_dead"])
    for key in sorted({keyf(r) for r in rows}):
        by = {r["layout"]: r for r in rows if keyf(r) == key}
        cells = " ".join(f"{by[n]['loss_mean']:>6.4f}" if n in by else f"{'-':>6}" for n in names)
        best = min(by[n]["loss_mean"] for n in ("sem_smart", "sem_smart_saa", "sem_smart_rmin2") if n in by)
        uni = by["sem_uniform"]["loss_mean"]
        if key[2] <= 1.0:
            gate = "n/a"  # 1 copy each: nothing to allocate, differences are placement noise
        elif key[3] == 1:
            gate = "PASS" if best <= uni + GATE_TOL else "FAIL"  # no worse on a single failure
        else:
            gate = "PASS" if best < uni - GATE_TOL else "FAIL"  # strictly better on multi-node failures
        print(f"{key[0]:>5} {key[1]:>2} {key[2]:>5} {key[3]:>2} {cells}   {gate}")

    print("\nWorst-topic recall at the LARGEST failure level, mean over failure sets (higher is better)")
    print(f"{'zipf':>5} {'N':>2} {'B':>5} {'k':>2} " + " ".join(f"{s:>6}" for s in short))
    for key in sorted({keyf(r) for r in rows}):
        if key[3] != max(failure_levels(key[1])):
            continue
        by = {r["layout"]: r for r in rows if keyf(r) == key}
        cells = " ".join(f"{by[n]['worst_topic_mean']:>6.3f}" if n in by else f"{'-':>6}" for n in names)
        print(f"{key[0]:>5} {key[1]:>2} {key[2]:>5} {key[3]:>2} {cells}")

    one = [r for r in rows if r["k_dead"] == 1]
    print("\nHealthy recall / load imbalance (max/mean) at zipf=max, per layout (first N, budget):")
    zmax = max(q3["zipf"])
    for r in one:
        if r["zipf"] == zmax and r["N"] == q3["nodes"][0] and r["budget"] == q3["budgets"][0]:
            print(f"  {r['layout']:<22} healthy={r['healthy_recall']:.3f}  imbalance={r['load_imbalance']:.2f}  "
                  f"saa_relaxed={r['saa_relaxed']}")

    # Model validation: predicted vs observed loss (semantic layouts).
    sem = [r for r in rows if r["model_loss"] is not None]
    pred = np.array([r["model_loss"] for r in sem])
    obs = np.array([r["loss_mean"] for r in sem])
    corr = float(np.corrcoef(pred, obs)[0, 1]) if pred.std() > 0 and obs.std() > 0 else float("nan")
    print(f"\nModel validation: corr(predicted, observed loss) = {corr:.3f} over {len(sem)} configs")

    # Plot: loss vs budget at the largest failure level, one panel per (zipf, N).
    combos = [(a, N) for a in q3["zipf"] for N in q3["nodes"]]
    fig, axes = plt.subplots(len(q3["zipf"]), len(q3["nodes"]), figsize=(5 * len(q3["nodes"]), 3.4 * len(q3["zipf"])),
                             squeeze=False)
    for (a, N), ax in zip(combos, axes.flat):
        kd = max(failure_levels(N))
        for n, s in zip(names, short):
            pts = sorted((r["budget"], r["loss_mean"]) for r in rows
                         if r["zipf"] == a and r["N"] == N and r["k_dead"] == kd and r["layout"] == n)
            if pts:
                ax.plot(*zip(*pts), marker="o", ms=3, label=s, ls=":" if n == "hash" else "-")
        ax.set(title=f"zipf={a}, N={N}, {kd} nodes dead", xlabel="budget (x corpus)", ylabel="mean recall loss")
    axes.flat[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(res / "q3_loss_vs_budget.png", dpi=150)
    print(f"-> {res}")


if __name__ == "__main__":
    main()
