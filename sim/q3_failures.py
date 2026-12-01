"""Q3: at equal storage, does value-aware allocation beat uniform under failures — including 1 node?

Layouts (all at the same budget in vectors, all placed with anti-affinity on N nodes):
    hash             (a) hash shards, uniform copies, scatter-gather to every live shard
    sem_uniform      (b) k-means shards, uniform copies, top-m routing
    sem_popularity / sem_irreplaceability / sem_smart   allocator ablation
    sem_smart_saa    smart + semantic anti-affinity                 = proposed (c)
    sem_smart_rmin2  smart with every shard >= 2 copies (budgets >= 2x only)
    hyb_uniform / hyb_smart   HYBRID: semantic primary + backup striped over the other N-1 nodes
                     (interleaved declustering); below 2x the allocator (random / w*u) picks which
                     shards get a backup, above 2x extra full replicas of hot shards

w_s / u_s are measured on the WARM-UP set; everything reported is measured on the TEST set. Failures
are enumerated exactly: every set of k dead nodes (C(8,4) = 70 at most). A shard is lost when all its
copies are dead; semantic queries then contact their next-closest live shards, hash loses those vectors.
Per layout: mean / min / 10th-percentile recall over failure sets, worst-topic recall, gold hit, load
imbalance, and the model-predicted loss next to the observed one.

Gates: (1) mean loss: sem_smart(_saa) beats sem_uniform at k >= 25% of nodes, no worse at k = 1.
       (2) worst topic: a hybrid lifts worst-topic recall by >= 0.05 over sem_uniform without
           costing mean recall (striping spreads the same expected loss across topics).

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
import pandas as pd

from prep import allocator
from prep.config import data_dir, load_config
from prep.placement import fallback_neighbours, place, stripe_backups
from prep.sharding import load_or_build
from sim import common
from sim.q2_value import failure_levels, shard_values

GATE_TOL = 0.002  # recall points; smaller differences are treated as ties


def topic_recall(rec: np.ndarray, weights: np.ndarray, topics: np.ndarray) -> tuple[float, float]:
    """(worst, 10th-percentile) mean recall over real topics (background '(other)'/'(none)' excluded).
    The worst topic is noisy with ~20 test questions per topic; the 10th percentile is the stabler view."""
    per_topic = [float(np.average(rec[topics == t], weights=weights[topics == t]))
                 for t in np.unique(topics) if t not in common.BACKGROUND_TOPICS]
    return min(per_topic), float(np.percentile(per_topic, 10))


def alive(layout, dead, N):
    """(shard_available (S,), chunk_alive (n_chunks,) or None, shard_degraded (S,) or None)."""
    pl, sh = layout["placement"], layout["shards"]
    full_av = pl.available(dead)
    stripe = layout.get("stripe")
    if stripe is None:
        return full_av, None, None
    node_up = np.ones(N, bool)
    node_up[list(dead)] = False
    backup_up = (stripe >= 0) & node_up[np.maximum(stripe, 0)]
    chunk_alive = full_av[sh.assign] | backup_up
    # A degraded shard stays routable while any of its vectors survive (served from backup pieces).
    shard_av = np.bincount(sh.assign, weights=chunk_alive, minlength=sh.S) > 0
    degraded = shard_av & (np.bincount(sh.assign, weights=~chunk_alive, minlength=sh.S) > 0)
    return shard_av, chunk_alive, degraded


def evaluate(layout, test, chunk_doc, k, weights, N, kd):
    """Recall statistics over every set of kd dead nodes."""
    sh, order, m = layout["shards"], layout["order"], layout["m"]
    truth_sh, deep_sh = sh.assign[test.truth], sh.assign[test.deep]
    sizes = sh.sizes
    recs, worsts, p10s, golds, lost, vec_lost, contacts = [], [], [], [], [], [], []
    for dead in itertools.combinations(range(N), kd):
        av, chunk_alive, degraded = alive(layout, dead, N)
        mask = common.contacted(order, m if m else sh.S, av)  # hash: m=None -> every live shard
        if degraded is not None and degraded.any():
            # A partly lost shard still answers, but the router also adds the next-closest shard for
            # each degraded one, just as it falls back past a fully lost shard in the other layouts.
            extra = (mask & degraded[None, :]).sum(axis=1)
            mask = common.contacted(order, m + extra, av)
        t_alive = None if chunk_alive is None else chunk_alive[test.truth]
        d_alive = None if chunk_alive is None else chunk_alive[test.deep]
        rec = common.recall(mask, truth_sh, t_alive)
        hit, _ = common.gold_hit(mask, deep_sh, test.deep, chunk_doc, test.gold_doc, k, d_alive)
        recs.append(float(np.average(rec, weights=weights)))
        worst, p10 = topic_recall(rec, weights, test.topic)
        worsts.append(worst)
        p10s.append(p10)
        golds.append(float(np.average(hit, weights=weights)))
        lost.append(int((~av).sum()))
        vec_lost.append(float(1 - chunk_alive.mean()) if chunk_alive is not None
                        else float(sizes[~av].sum() / sizes.sum()))
        contacts.append(float(mask.sum(axis=1).mean()))
    recs = np.array(recs)
    return {
        "recall_mean": float(recs.mean()), "recall_min": float(recs.min()),
        "recall_p10": float(np.percentile(recs, 10)), "worst_topic_mean": float(np.mean(worsts)),
        "worst_topic_min": float(np.min(worsts)), "topic_p10_mean": float(np.mean(p10s)),
        "gold_hit_mean": float(np.mean(golds)),
        "shards_lost_mean": float(np.mean(lost)), "vectors_lost_mean": float(np.mean(vec_lost)),
        "contacted_mean": float(np.mean(contacts)), "n_failure_sets": len(recs),
    }


def hybrid(sem, r, sizes, N, w):
    """Hybrid layout from an allocation r (same storage accounting as replicas: sum r_s * c_s):
        r_s = 1   primary only
        r_s = 2   primary + backup striped over the other N-1 nodes (interleaved declustering)
        r_s >= 3  primary + striped backup + (r_s - 2) extra FULL replicas (for hot-shard load)
    """
    full = np.where(r >= 3, r - 1, 1)
    pl = place(full, sizes, N, load=w)
    homes = np.array([ns[0] for ns in pl.nodes])
    return pl, stripe_backups(sem.assign, homes, r >= 2, N)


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

    # Hybrid: semantic primary + striped backup. Below 2x the allocator picks which shards get a backup.
    for name, r in (("hyb_uniform", specs["sem_uniform"][0]), ("hyb_smart", specs["sem_smart"][0])):
        pl, stripe = hybrid(sem, r, sizes_sem, N, w)
        layouts[name] = dict(shards=sem, order=sem_order, m=m, r=r, w=w, u=None, placement=pl, stripe=stripe)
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
    names = ["hash", "sem_uniform", "sem_popularity", "sem_irreplaceability", "sem_smart", "sem_smart_saa",
             "sem_smart_rmin2", "hyb_uniform", "hyb_smart"]
    short = ["hash", "uni", "pop", "irr", "smart", "s+saa", "s_r2", "hyb_u", "hyb_s"]
    keyf = lambda r: (r["zipf"], r["N"], r["budget"], r["k_dead"])
    keys = sorted({keyf(r) for r in rows})
    group = {key: {r["layout"]: r for r in rows if keyf(r) == key} for key in keys}
    head = f"{'zipf':>5} {'N':>2} {'B':>5} {'k':>2} " + " ".join(f"{s:>6}" for s in short)

    print("\nMean recall LOSS vs healthy over all failure sets (lower is better)")
    print(head + "   gate(smart vs uni)")
    for key in keys:
        by = group[key]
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

    for metric, title, lift in (
        ("worst_topic_mean", "WORST-topic recall", 0.05),
        ("topic_p10_mean", "10th-percentile topic recall (stabler than the single worst topic)", 0.03),
    ):
        print(f"\n{title} at the LARGEST failure level, mean over failure sets (higher is better)")
        print(head + "   gate(hybrid vs uni)")
        for key in keys:
            if key[3] != max(failure_levels(key[1])):
                continue
            by = group[key]
            cells = " ".join(f"{by[n][metric]:>6.3f}" if n in by else f"{'-':>6}" for n in names)
            hyb = max(("hyb_uniform", "hyb_smart"), key=lambda n: by[n][metric])
            uni = by["sem_uniform"]
            # Hybrid must lift the weak topics clearly without costing mean recall.
            ok = by[hyb][metric] >= uni[metric] + lift and by[hyb]["loss_mean"] <= uni["loss_mean"] + GATE_TOL
            gate = "n/a" if key[2] <= 1.0 else ("PASS" if ok else "FAIL")
            print(f"{key[0]:>5} {key[1]:>2} {key[2]:>5} {key[3]:>2} {cells}   {gate}")

    print("\nShards contacted per query at the largest failure level (failure-path cost; hash = all live)")
    print(head)
    for key in keys:
        if key[3] != max(failure_levels(key[1])) or key[0] != q3["zipf"][-1]:
            continue
        by = group[key]
        print(f"{key[0]:>5} {key[1]:>2} {key[2]:>5} {key[3]:>2} "
              + " ".join(f"{by[n]['contacted_mean']:>6.1f}" if n in by else f"{'-':>6}" for n in names))

    print("\nShare of VECTORS lost at the largest failure level (same budget -> hybrid should match uni)")
    print(head)
    for key in keys:
        if key[3] != max(failure_levels(key[1])) or key[0] != q3["zipf"][0]:
            continue
        by = group[key]
        print(f"{key[0]:>5} {key[1]:>2} {key[2]:>5} {key[3]:>2} "
              + " ".join(f"{by[n]['vectors_lost_mean']:>6.3f}" if n in by else f"{'-':>6}" for n in names))

    zmax = max(q3["zipf"])
    b_show = 2.0 if 2.0 in q3["budgets"] else q3["budgets"][-1]
    print(f"\nHealthy recall / load imbalance (max/mean node load) at zipf={zmax}, budget={b_show}:")
    for r in rows:
        if r["zipf"] == zmax and r["budget"] == b_show and r["k_dead"] == 1:
            print(f"  N={r['N']} {r['layout']:<22} healthy={r['healthy_recall']:.3f}  "
                  f"imbalance={r['load_imbalance']:.2f}  saa_relaxed={r['saa_relaxed']}")

    _model_check(group, keys)
    _plot(rows, res, q3, names, short)
    print(f"-> {res}")


def _model_check(group, keys):
    """Does the model RANK allocators correctly within a configuration? (The pooled correlation mostly
    reflects budget and failure level, which any model gets right.)"""
    pooled = [r for by in group.values() for r in by.values() if r["model_loss"] is not None]
    pred = np.array([r["model_loss"] for r in pooled])
    obs = np.array([r["loss_mean"] for r in pooled])
    corr = float(np.corrcoef(pred, obs)[0, 1]) if pred.std() > 0 and obs.std() > 0 else float("nan")
    rhos, agree = [], []
    for key in keys:
        cand = [r for r in group[key].values() if r["model_loss"] is not None]
        p = np.array([r["model_loss"] for r in cand])
        o = np.array([r["loss_mean"] for r in cand])
        if len(cand) < 3 or o.max() - o.min() < GATE_TOL or p.std() == 0:
            continue  # nothing to rank (e.g. 1x budget, or no loss at all)
        rhos.append(float(pd.Series(p).rank().corr(pd.Series(o).rank())))
        agree.append(bool(o[np.argmin(p)] <= o.min() + GATE_TOL))
    print(f"\nModel check: pooled corr(predicted, observed) = {corr:.3f} over {len(pooled)} rows")
    if rhos:
        print(f"  within-config rank corr: mean {np.nanmean(rhos):.2f} over {len(rhos)} configs; "
              f"model's best allocator is (tied-)best observed in {np.mean(agree):.0%} of them")


def _plot(rows, res, q3, names, short):
    """Mean loss and worst-topic recall vs budget at the largest failure level, per (zipf, N)."""
    for metric, ylabel, fname in (("loss_mean", "mean recall loss", "q3_loss_vs_budget.png"),
                                  ("worst_topic_mean", "worst-topic recall", "q3_worst_topic_vs_budget.png")):
        combos = [(a, N) for a in q3["zipf"] for N in q3["nodes"]]
        fig, axes = plt.subplots(len(q3["zipf"]), len(q3["nodes"]),
                                 figsize=(5 * len(q3["nodes"]), 3.4 * len(q3["zipf"])), squeeze=False)
        for (a, N), ax in zip(combos, axes.flat):
            kd = max(failure_levels(N))
            for n, s in zip(names, short):
                pts = sorted((r["budget"], r[metric]) for r in rows
                             if r["zipf"] == a and r["N"] == N and r["k_dead"] == kd and r["layout"] == n)
                if pts:
                    ax.plot(*zip(*pts), marker="o", ms=3, label=s,
                            ls=":" if n == "hash" else ("--" if n.startswith("hyb") else "-"))
            ax.set(title=f"zipf={a}, N={N}, {kd} nodes dead", xlabel="budget (x corpus)", ylabel=ylabel)
        axes.flat[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(res / fname, dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
