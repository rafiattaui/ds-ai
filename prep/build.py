"""Run the offline pipeline steps.

    uv run python -m prep.build --config sim/config.yaml                     # full corpus (GB10)
    uv run python -m prep.build --config sim/config.yaml --subsample 2000    # quick dev run on CPU
    uv run python -m prep.build --config sim/config.yaml --steps truth       # rerun one step

Outputs go to data/full or data/sub<N>:
    chunks.parquet, test.parquet, warmup.parquet         (step: data)
    vectors.npy, test_vectors.npy, warmup_vectors.npy    (step: embed)
    ground_truth.npy (+ _scores), warmup_truth.npy       (step: truth)
    meta_<step>.json                                     (config + git commit for each step)
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from prep import data, embed, truth
from prep.config import data_dir, load_config, run_header, set_seed, write_meta

STEPS = ("data", "embed", "truth")


def step_data(cfg, out):
    rng = set_seed(cfg["seed"])
    model = embed.load_model(cfg)
    chunks, test, warmup = data.build(cfg, rng, embed.token_counter(model))
    chunks.to_parquet(out / "chunks.parquet")
    test.to_parquet(out / "test.parquet")
    warmup.to_parquet(out / "warmup.parquet")
    stats = {
        "n_docs": int(chunks["doc_id"].nunique()),
        "n_chunks": len(chunks),
        "n_split_docs": int((chunks.groupby("doc_id").size() > 1).sum()),
        "n_test": len(test),
        "n_warmup": len(warmup),
        "n_topics": int(chunks["topic"].nunique()),
        "share_no_topic": float((chunks["topic"] == data.NO_TOPIC).mean()),
        "share_other_topic": float((chunks["topic"] == data.OTHER_TOPIC).mean()),
        "largest_topic_share": float(chunks["topic"].value_counts(normalize=True).iloc[0]),
    }
    write_meta(out / "meta_data.json", run_header(cfg, "data", stats=stats))
    print(stats)


def step_embed(cfg, out):
    set_seed(cfg["seed"])
    ecfg = cfg["embed"]
    model = embed.load_model(cfg)
    chunks = pd.read_parquet(out / "chunks.parquet")
    np.save(out / "vectors.npy", embed.encode(model, chunks["text"].tolist(), ecfg["batch_size"]))
    for name in ("test", "warmup"):
        qs = pd.read_parquet(out / f"{name}.parquet")["question"].tolist()
        np.save(out / f"{name}_vectors.npy", embed.encode(model, qs, ecfg["batch_size"], ecfg["query_prompt"]))
    write_meta(out / "meta_embed.json", run_header(cfg, "embed", device=str(model.device)))


def step_truth(cfg, out):
    k, k_deep = cfg["truth"]["k"], cfg["truth"]["k_deep"]
    device = embed.pick_device(cfg["embed"]["device"])
    corpus = np.load(out / "vectors.npy")
    chunk_doc = pd.read_parquet(out / "chunks.parquet", columns=["doc_id"])["doc_id"].to_numpy()
    stats = {}
    for name, fname in (("test", "ground_truth"), ("warmup", "warmup_truth")):
        # Deep list: the exact top-k among any subset of shards is the first k deep entries in that subset,
        # so the simulation can evaluate routing and failures without re-searching.
        deep, deep_scores = truth.exact_topk(np.load(out / f"{name}_vectors.npy"), corpus, k_deep, device)
        ids, scores = deep[:, :k], deep_scores[:, :k]
        np.save(out / f"{fname}.npy", ids)
        np.save(out / f"{fname}_scores.npy", scores)
        np.save(out / f"{fname}_deep.npy", deep)
        gold = pd.read_parquet(out / f"{name}.parquet", columns=["gold_doc"])["gold_doc"].to_numpy()
        stats[f"{name}_gold_hit@{k}"] = truth.gold_hit_rate(ids, chunk_doc, gold)
    write_meta(out / "meta_truth.json", run_header(cfg, "truth", device=device, stats=stats))
    print(stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--subsample", type=int, default=None, help="number of pqa_artificial docs (dev runs)")
    ap.add_argument("--steps", default=",".join(STEPS))
    args = ap.parse_args()

    cfg = load_config(args.config, args.subsample)
    out = data_dir(cfg)
    for step in args.steps.split(","):
        if step not in STEPS:
            raise SystemExit(f"unknown step {step!r}; choose from {STEPS}")
        print(f"== {step} -> {out}")
        globals()[f"step_{step}"](cfg, out)


if __name__ == "__main__":
    main()
