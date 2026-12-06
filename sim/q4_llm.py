"""Q4: does RAG answer accuracy actually respond to retrieval?

On a seeded sample of pqa_labeled test questions, ask the LLM (Ollama, temperature 0, fixed prompt,
answer constrained to yes/no/maybe) under three conditions:
    none       no context (what the model knows on its own)
    gold       the question's own abstract (best possible retrieval)
    retrieved  top-k chunks from healthy semantic routing at m* (what the system would give)
Report accuracy with 95% Wilson intervals, the majority-class baseline, and the paired gold-vs-none
difference with a bootstrap interval.

Gate: gold - none >= ~10 points -> RAG accuracy is a usable headline metric; otherwise demote it.

Answers are cached in results/sim/<run>/q4_cache.jsonl keyed by (qid, condition, chunk ids), so a rerun
only asks for what is missing.

    uv run python -m sim.q4_llm --config sim/config.yaml [--subsample N] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from prep.config import data_dir, load_config
from prep.sharding import load_or_build
from sim import common

LABELS = ("yes", "no", "maybe")
SYSTEM = (
    "You are a biomedical expert answering research questions. "
    "Answer with exactly one of: yes, no, maybe."
)
SCHEMA = {"type": "object", "properties": {"answer": {"type": "string", "enum": list(LABELS)}},
          "required": ["answer"]}


def prompt(question: str, context: list[str] | None) -> str:
    if not context:
        return f"Question: {question}\n\nAnswer yes, no, or maybe."
    ctx = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(context))
    return f"Context:\n{ctx}\n\nQuestion: {question}\n\nUsing the context, answer yes, no, or maybe."


def ask(client: httpx.Client, llm: dict, seed: int, text: str) -> str:
    r = client.post(f"{llm['url']}/api/chat", json={
        "model": llm["model"],
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        "format": SCHEMA,
        "stream": False,
        "options": {"temperature": llm["temperature"], "seed": seed, "num_predict": 32,
                    **({"num_ctx": llm["num_ctx"]} if llm.get("num_ctx") else {})},
    })
    r.raise_for_status()
    try:
        ans = json.loads(r.json()["message"]["content"])["answer"].strip().lower()
    except (KeyError, ValueError, AttributeError):
        ans = "invalid"
    return ans if ans in LABELS else "invalid"


def wilson(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = correct / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, seed: int, n_boot: int = 5000) -> tuple[float, float]:
    """95% interval of mean(a - b) over questions."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    diffs = (a[idx] - b[idx]).mean(axis=1)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--subsample", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true", help="build prompts and print two; do not call the LLM")
    args = ap.parse_args()
    cfg = load_config(args.config, args.subsample)
    llm, seed, k = cfg["llm"], cfg["seed"], cfg["llm"]["top_k_context"]
    out = data_dir(cfg)
    res = Path(cfg["sim"]["results"]) / out.name
    res.mkdir(parents=True, exist_ok=True)

    chunks = pd.read_parquet(out / "chunks.parquet", columns=["chunk_id", "doc_id", "text"])
    texts = chunks["text"].to_numpy()
    doc_chunks = chunks.groupby("doc_id")["chunk_id"].apply(list).to_dict()
    test = pd.read_parquet(out / "test.parquet")
    corpus = common.load(out)

    # Retrieved context: healthy semantic routing at m* (chosen on warm-up), exact top-k within contacted shards.
    S = cfg["sim"]["q3"]["S"]
    sem = load_or_build(out, corpus.vectors, "semantic", S, cfg)
    m = cfg["sim"]["q3"]["m"] or common.smallest_m(sem.route_order(corpus.warmup.vectors),
                                                   sem.assign[corpus.warmup.truth], cfg["sim"]["recall_target"])
    mask = common.contacted(sem.route_order(corpus.test.vectors), m)
    deep_sh = sem.assign[corpus.test.deep]
    reach = mask[np.arange(len(mask))[:, None], deep_sh]

    pick = np.sort(np.random.default_rng(seed).choice(len(test), size=min(llm["n_questions"], len(test)), replace=False))
    jobs = []
    for i in pick:
        q = test.iloc[i]
        retrieved = corpus.test.deep[i][reach[i]][:k].tolist()
        for cond, ids in (("none", []), ("gold", doc_chunks[q["gold_doc"]]), ("retrieved", retrieved)):
            jobs.append({"qid": int(q["qid"]), "condition": cond, "chunk_ids": [int(c) for c in ids],
                         "label": q["answer"], "question": q["question"]})

    if args.dry_run:
        for j in jobs[:3]:
            print(f"--- {j['condition']} (label={j['label']})\n{prompt(j['question'], [texts[c] for c in j['chunk_ids']])[:600]}\n")
        print(f"{len(jobs)} prompts for {len(pick)} questions, m={m}, k={k}; no LLM calls made.")
        return

    cache_path = res / "q4_cache.jsonl"
    key = lambda j: f"{llm['model']}|{j['qid']}|{j['condition']}|{','.join(map(str, sorted(j['chunk_ids'])))}"
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            cache[c["key"]] = c["answer"]

    todo = [j for j in jobs if key(j) not in cache]
    print(f"{len(jobs)} prompts, {len(jobs) - len(todo)} cached, asking {llm['model']} for {len(todo)}")
    with httpx.Client(timeout=llm["timeout_s"]) as client, cache_path.open("a", encoding="utf-8") as f:
        for n, j in enumerate(todo, 1):
            ans = ask(client, llm, seed, prompt(j["question"], [texts[c] for c in j["chunk_ids"]]))
            cache[key(j)] = ans
            f.write(json.dumps({"key": key(j), "answer": ans}) + "\n")
            f.flush()
            if n % 50 == 0:
                print(f"  {n}/{len(todo)}")

    for j in jobs:
        j["answer"] = cache[key(j)]
        j["correct"] = int(j["answer"] == j["label"])

    log = common.Jsonl(res / "q4_llm.jsonl", cfg, "q4_llm", data=str(out), m=m, n_questions=len(pick))
    df = pd.DataFrame(jobs)
    labels = df[df["condition"] == "none"]["label"]
    majority = labels.value_counts(normalize=True)
    print(f"\nLabels: {majority.round(3).to_dict()}  -> majority-class accuracy {majority.iloc[0]:.3f}")
    print(f"{'condition':>10} {'acc':>6} {'95% CI':>15} {'invalid':>8}")
    acc = {}
    for cond in ("none", "gold", "retrieved"):
        d = df[df["condition"] == cond]
        c, n = int(d["correct"].sum()), len(d)
        lo, hi = wilson(c, n)
        acc[cond] = d.sort_values("qid")["correct"].to_numpy()
        inv = int((d["answer"] == "invalid").sum())
        log.write({"condition": cond, "accuracy": c / n, "ci": [lo, hi], "n": n, "invalid": inv,
                   "answers": d["answer"].value_counts().to_dict()})
        print(f"{cond:>10} {c / n:>6.3f}   [{lo:.3f}, {hi:.3f}] {inv:>8}")

    for a, b in (("gold", "none"), ("retrieved", "none"), ("gold", "retrieved")):
        diff = float((acc[a] - acc[b]).mean())
        lo, hi = paired_bootstrap(acc[a], acc[b], seed)
        log.write({"diff": f"{a}-{b}", "mean": diff, "ci": [lo, hi]})
        print(f"{a + ' - ' + b:>18}: {diff:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
    gap = float((acc["gold"] - acc["none"]).mean())
    print(f"\nGate (gold - none >= 0.10): {'PASS' if gap >= 0.10 else 'FAIL'}")
    log.close()
    print(f"-> {res}")


if __name__ == "__main__":
    main()
