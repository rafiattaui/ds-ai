"""Q2: is there anything for the allocator to optimise?

On the WARM-UP set (never test), at fan-out m, for each skew level:
    w_s    = share of query->shard contacts that go to shard s
    u_s    = 1 - recall(s down, fallback used) / recall(s up), over queries that contact s
    loss_s = drop in mean recall when s alone is down (direct measurement of what w_s*u_s approximates)
Then report how concentrated w, u, w*u and loss_s are (CV, Gini, share held by the top 20% of shards),
and the MODEL-predicted loss of each allocator vs uniform at equal budget (Q3 measures it for real).

Gate: w*u concentrated (top 20% of shards hold most of the loss) -> smart allocation has room to win.

    uv run python -m sim.q2_value --config sim/config.yaml [--subsample N]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from prep import allocator
from prep.config import data_dir, load_config
from prep.sharding import load_or_build
from sim import common


def shard_values(order, truth_sh, m, weights):
    """Return w, u, loss (each (S,)) and baseline weighted recall."""
    S = order.shape[1]
    base_mask = common.contacted(order, m)
    rec0 = common.recall(base_mask, truth_sh)
    contacts = (base_mask * weights[:, None]).sum(axis=0)
    w = contacts / contacts.sum()
    u, loss = np.zeros(S), np.zeros(S)
    for s in range(S):
        av = np.ones(S, bool)
        av[s] = False
        rec_s = common.recall(common.contacted(order, m, av), truth_sh)
        hit = base_mask[:, s]
        denom = np.sum(weights[hit] * rec0[hit])
        u[s] = 1 - np.sum(weights[hit] * rec_s[hit]) / denom if denom > 0 else 0.0
        loss[s] = np.sum(weights * (rec0 - rec_s))
    return w, u, loss, float(np.sum(weights * rec0))


def failure_levels(N: int) -> list[int]:
    return sorted({1, max(1, math.ceil(0.25 * N)), N // 2})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--subsample", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config, args.subsample)
    q2 = cfg["sim"]["q2"]
    out = data_dir(cfg)
    res = Path(cfg["sim"]["results"]) / out.name

    corpus = common.load(out)
    wu = corpus.warmup
    sh = load_or_build(out, corpus.vectors, "semantic", q2["S"], cfg)
    sizes = sh.sizes
    order = sh.route_order(wu.vectors)
    truth_sh = sh.assign[wu.truth]
    m = q2["m"] or common.smallest_m(order, truth_sh, cfg["sim"]["recall_target"])

    log = common.Jsonl(res / "q2_value.jsonl", cfg, "q2_value", data=str(out), S=q2["S"], m=m)
    fig, axes = plt.subplots(1, len(q2["zipf"]), figsize=(4 * len(q2["zipf"]), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    print(f"S={q2['S']} m={m}  (sizes: CV={common.cv(sizes):.2f})")
    print(f"{'zipf':>5} {'var':>6} {'CV':>6} {'Gini':>6} {'top20%':>7}")

    for ax, a in zip(axes, q2["zipf"]):
        weights = common.zipf_weights(wu.topic, a, cfg["seed"], corpus.topics)
        w, u, loss, base = shard_values(order, truth_sh, m, weights)
        conc = {}
        for name, x in (("size", sizes), ("w", w), ("u", u), ("w*u", w * u), ("loss", loss)):
            conc[name] = {"cv": common.cv(x), "gini": common.gini(x), "top20": common.top_share(x)}
            print(f"{a:>5} {name:>6} {conc[name]['cv']:>6.2f} {conc[name]['gini']:>6.2f} {conc[name]['top20']:>7.2f}")
        corr = float(np.corrcoef(w * u, loss)[0, 1]) if loss.std() > 0 else float("nan")
        log.write({"zipf": a, "base_recall": base, "w": w, "u": u, "loss": loss,
                   "concentration": conc, "corr_wu_loss": corr})
        # Only queries that contact s change when s is removed, so loss_s = u_s * (weighted recall of those
        # queries) ∝ w_s * u_s by construction: this is a sanity check, NOT validation of the model.
        print(f"{'':>5} corr(w*u, loss) = {corr:.2f} (identity check, not evidence)   baseline recall = {base:.3f}")

        # Model-predicted loss (k random nodes die at once) for each allocator vs uniform at equal budget.
        for N in q2["nodes"]:
            for factor in q2["budgets"]:
                B = allocator.budget_from_factor(sizes, factor)
                allocs = {"uniform": allocator.allocate(sizes, B, mode="uniform", r_max=N, seed=cfg["seed"])}
                for mode in ("popularity", "irreplaceability", "smart"):
                    allocs[mode] = allocator.allocate(sizes, B, mode=mode, w=w, u=u, p=q2["p"], beta=q2["beta"], r_max=N)
                if factor >= 2:
                    allocs["smart_rmin2"] = allocator.allocate(sizes, B, mode="smart", w=w, u=u, p=q2["p"],
                                                               beta=q2["beta"], r_min=2, r_max=N)
                for kd in failure_levels(N):
                    row = {"zipf": a, "N": N, "budget": factor, "k_dead": kd}
                    for name, r in allocs.items():
                        row[name] = allocator.loss_k_failures(w, u, r, N, kd)
                    log.write({"model_loss": row})

        ax.bar(range(len(w)), np.sort(w * u)[::-1])
        ax.set(title=f"zipf a={a}", xlabel="shard (sorted)")
    axes[0].set_ylabel("w_s * u_s")
    fig.suptitle(f"Q2: value concentration across shards (S={q2['S']}, m={m}, warm-up set)")
    fig.tight_layout()
    fig.savefig(res / "q2_value.png", dpi=150)
    log.close()

    _print_model_table(res / "q2_value.jsonl")
    print(f"-> {res}")


def _print_model_table(path: Path):
    import json

    rows = [json.loads(l)["model_loss"] for l in path.read_text(encoding="utf-8").splitlines() if '"model_loss"' in l]
    print("\nModel-predicted expected recall loss (lower is better):")
    print(f"{'zipf':>5} {'N':>3} {'B':>4} {'k':>3} {'uniform':>8} {'pop':>8} {'irr':>8} {'smart':>8} {'smart_r2':>8}")
    for r in rows:
        print(f"{r['zipf']:>5} {r['N']:>3} {r['budget']:>4} {r['k_dead']:>3} {r['uniform']:>8.4f} {r['popularity']:>8.4f} "
              f"{r['irreplaceability']:>8.4f} {r['smart']:>8.4f} {r.get('smart_rmin2', float('nan')):>8.4f}")


if __name__ == "__main__":
    main()
