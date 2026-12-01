"""Q1: is semantic routing actually cheaper than hash scatter-gather at matched recall?

For each S, sweep fan-out m and record recall@k, gold-abstract hit@k, shards contacted, and the share
of stored vectors searched (work). Hash must contact all S shards to reach full recall; contacting
fewer gives recall ≈ m/S. m* (smallest m reaching the target recall) is chosen on the WARM-UP set and
then reported on the test set.

Gate: target recall at m* <= S/4 (under ~30% of hash's work) -> speed claim plausible.

    uv run python -m sim.q1_routing --config sim/config.yaml [--subsample N]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from prep.config import data_dir, load_config
from prep.sharding import load_or_build
from sim import common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--subsample", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config, args.subsample)
    out = data_dir(cfg)
    res = Path(cfg["sim"]["results"]) / out.name
    target, k = cfg["sim"]["recall_target"], cfg["truth"]["k"]

    corpus = common.load(out)
    log = common.Jsonl(res / "q1_routing.jsonl", cfg, "q1_routing", data=str(out))
    summary = []
    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    for S in cfg["sharding"]["S"]:
        for kind in ("semantic", "hash"):
            sh = load_or_build(out, corpus.vectors, kind, S, cfg)
            sizes = sh.sizes
            # Hash has no routing, so it must scatter-gather to all S shards; only semantic picks m.
            m_star = S if kind == "hash" else common.smallest_m(
                sh.route_order(corpus.warmup.vectors), sh.assign[corpus.warmup.truth], target)
            t = corpus.test
            order = sh.route_order(t.vectors)
            truth_sh, deep_sh = sh.assign[t.truth], sh.assign[t.deep]
            curve = []
            for m in range(1, S + 1):
                mask = common.contacted(order, m)
                hit, short = common.gold_hit(mask, deep_sh, t.deep, corpus.chunk_doc, t.gold_doc, k)
                row = {
                    "S": S, "kind": kind, "m": m,
                    "recall": float(common.recall(mask, truth_sh).mean()),
                    "gold_hit": float(hit.mean()),
                    "gold_hit_short": short,
                    "work": float(common.work(mask, sizes).mean()),
                }
                log.write(row)
                curve.append(row)
            at = curve[m_star - 1]
            s = {
                "S": S, "kind": kind, "m_star": m_star, "m_star_over_S": m_star / S,
                "test_recall_at_m_star": at["recall"], "test_gold_hit_at_m_star": at["gold_hit"],
                "work_at_m_star": at["work"], "size_cv": common.cv(sizes),
                "size_max_over_mean": float(sizes.max() / sizes.mean()),
                "gate_pass": kind == "semantic" and m_star <= S / 4,
            }
            log.write({"summary": s})
            summary.append(s)
            ax.plot([r["work"] for r in curve], [r["recall"] for r in curve],
                    "-" if kind == "semantic" else ":", label=f"{kind} S={S}")
            if kind == "semantic":
                ax.plot(at["work"], at["recall"], "o", color=ax.lines[-1].get_color())

    ax.axhline(target, color="grey", lw=0.8, ls="--")
    ax.set(xlabel="share of vectors searched per query (work)", ylabel=f"recall@{k}",
           title="Q1: recall vs search work (dot = m* from warm-up)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(res / "q1_recall_vs_work.png", dpi=150)
    log.close()

    print(f"{'S':>4} {'kind':>9} {'m*':>4} {'m*/S':>6} {'recall':>7} {'gold':>6} {'work':>6} {'sizeCV':>7}  gate")
    for s in summary:
        print(f"{s['S']:>4} {s['kind']:>9} {s['m_star']:>4} {s['m_star_over_S']:>6.2f} {s['test_recall_at_m_star']:>7.3f} "
              f"{s['test_gold_hit_at_m_star']:>6.3f} {s['work_at_m_star']:>6.2f} {s['size_cv']:>7.2f}  "
              f"{'PASS' if s['gate_pass'] else ('-' if s['kind'] == 'hash' else 'FAIL')}")
    print(f"-> {res}")


if __name__ == "__main__":
    main()
