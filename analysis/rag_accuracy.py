"""H5: RAG answer accuracy from a scenario's logged retrievals, healthy and under failure.

    uv run python analysis/rag_accuracy.py results/scenarios/scale/full/<timestamp>/run.jsonl --nodes 8
    uv run python analysis/rag_accuracy.py <run1.jsonl> <run2.jsonl>      # runs of one scenario, combined
Options: --nodes N (one node count of a scaling run)  --layouts hash,hybrid  --sets 20 (seeded subset of the
         failure sets, the same for every layout)  --questions 500 (seeded subset)  --parallel 4  --dry-run

For every logged query the LLM (Ollama; model, prompt and settings from sim/config.yaml `llm`, the same prompt
as sim Q4) answers the question from the top-`top_k_context` chunks the system actually retrieved. Two
references per question: no context (the floor) and the gold abstract (the ceiling).
Answers are cached in results/rag/<data>/cache.jsonl by (model, context window, question, ordered chunk ids).
Most queries in most failure sets retrieve the same chunks as when healthy, so each distinct context is asked
only once: a 1,000-question, 70-set run needs a few thousand calls per layout, not 70,000. --dry-run counts
them without calling the LLM.

Report, per layout: accuracy healthy and under failure (mean over failure sets), the drop, 10th-percentile
and worst topic accuracy, with 95% bootstrap intervals and paired differences between layouts
(analysis/stats.py). Then H5, whether accuracy follows recall: the correlation between per-topic recall drops
and per-topic accuracy drops (cells = layout x failure set x topic), mean topic accuracy by topic-recall band,
and accuracy with vs without the gold abstract among the chunks given to the LLM.
Writes rag_summary.json and rag_answers.jsonl next to the (last) run file.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

import scenario_report as rep  # noqa: E402
from analysis import stats  # noqa: E402
from prep.config import load_config  # noqa: E402
from sim.q4_llm import LABELS, ask, prompt, wilson  # noqa: E402

BANDS = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.0001)]


# --------------------------------------------------------------------------------------------- selection


def subsample_of(header: dict) -> int | None:
    name = Path(header.get("data", "data/full")).name
    return int(name[3:]) if name.startswith("sub") else None


def select(df: pd.DataFrame, a) -> pd.DataFrame:
    """One row per (layout, phase, failure set, question): the first time it was asked."""
    if "nodes" in df and df["nodes"].nunique() > 1 and not a.nodes:
        raise SystemExit(f"this run has several node counts {sorted(df['nodes'].unique())}: pick one with --nodes")
    if a.nodes:
        df = df[df["nodes"] == a.nodes]
    if a.layouts:
        df = df[df["layout"].isin(a.layouts.split(","))]
    df = df[df["phase"].isin(["healthy", "failed"])]
    if a.sets:
        per_layout = [set(g.loc[g["phase"] == "failed", "kill_set"]) for _, g in df.groupby("layout")]
        common = sorted(set.intersection(*per_layout)) if per_layout else []
        keep = set(random.Random(0).sample(common, min(a.sets, len(common))))
        df = df[(df["phase"] == "healthy") | df["kill_set"].isin(keep)]
    if a.questions:
        qs = set(np.random.default_rng(0).choice(sorted(df["q"].unique()), size=a.questions, replace=False).tolist())
        df = df[df["q"].isin(qs)]
    if df.empty:
        raise SystemExit("nothing selected")
    return df.drop_duplicates(["layout", "phase", "kill_set", "q"], keep="first").reset_index(drop=True)


# --------------------------------------------------------------------------------------------- LLM


class AnswerCache:
    def __init__(self, path: Path):
        self.path, self.answers = path, {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                self.answers[rec["key"]] = rec["answer"]

    def fill(self, jobs: dict[str, tuple[str, list[int]]], llm: dict, seed: int, texts, parallel: int) -> None:
        todo = [k for k in jobs if k not in self.answers]
        print(f"{len(jobs)} distinct prompts, {len(jobs) - len(todo)} cached, asking {llm['model']} for {len(todo)} "
              f"({parallel} at a time)")
        if not todo:
            return
        t0 = time.time()
        with httpx.Client(timeout=llm["timeout_s"]) as client, ThreadPoolExecutor(parallel) as pool, \
                self.path.open("a", encoding="utf-8") as fh:
            futures = {pool.submit(ask, client, llm, seed, prompt(jobs[k][0], [texts[c] for c in jobs[k][1]])): k
                       for k in todo}
            for n, fut in enumerate(as_completed(futures), 1):
                k = futures[fut]
                self.answers[k] = fut.result()
                fh.write(json.dumps({"key": k, "answer": self.answers[k]}) + "\n")
                if n % 200 == 0 or n == len(todo):
                    fh.flush()
                    rate = n / (time.time() - t0)
                    print(f"  {n}/{len(todo)}  {rate:.1f}/s  eta {(len(todo) - n) / rate / 60:.0f} min")


def key_of(llm: dict, qid: int, ids) -> str:
    return f"{llm['model']}|ctx{llm.get('num_ctx') or 'default'}|{qid}|{','.join(str(int(i)) for i in ids)}"


# --------------------------------------------------------------------------------------------- H5


def topic_cells(mats_rec: dict, mats_acc: dict, T: np.ndarray, mult: np.ndarray):
    """Per (layout, failure set, topic): recall and accuracy, healthy minus failed (drops) and failed levels."""
    out = {"drop_r": [], "drop_a": [], "rec": [], "acc": []}
    for L in mats_rec:
        for M, drop, level in ((mats_rec[L], "drop_r", "rec"), (mats_acc[L], "drop_a", "acc")):
            wc = M["w"] * mult
            h = stats.topic_means(M["h"][None, :], wc, T)[0]
            f = stats.topic_means(M["F"], wc, T)
            out[drop].append((h[None, :] - f).ravel())
            out[level].append(f.ravel())
    out = {k: np.concatenate(v) if v else np.zeros(0) for k, v in out.items()}
    ok = np.isfinite(out["drop_r"]) & np.isfinite(out["drop_a"])
    return {k: v[ok] for k, v in out.items()}


def pearson(x, y) -> float:
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and x.std() > 0 and y.std() > 0 else float("nan")


def spearman(x, y) -> float:
    return pearson(pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy())


def h5(df: pd.DataFrame, topics: np.ndarray, C: np.ndarray) -> dict:
    n = len(topics)
    T = stats.topic_matrix(topics, rep.BACKGROUND)
    mats_rec, mats_acc = {}, {}
    for L, g in df.groupby("layout", sort=False):
        if (g["phase"] == "failed").any():
            mats_rec[L] = stats.kill_matrices(g, "recall", n)
            mats_acc[L] = stats.kill_matrices(g, "correct", n)
    if not mats_rec:
        return {}
    cells = topic_cells(mats_rec, mats_acc, T, np.ones(n))
    reps = [topic_cells(mats_rec, mats_acc, T, C[b]) for b in range(len(C))]
    r = pearson(cells["drop_r"], cells["drop_a"])
    boot = np.array([pearson(c["drop_r"], c["drop_a"]) for c in reps])
    bands = []
    for lo, hi in BANDS:
        sel = (cells["rec"] >= lo) & (cells["rec"] < hi)
        bands.append({"recall_band": [lo, min(hi, 1.0)], "cells": int(sel.sum()),
                      "accuracy": float(cells["acc"][sel].mean()) if sel.any() else float("nan")})
    return {"cells": int(len(cells["drop_r"])), "pearson_drop": r,
            "pearson_drop_ci": list(stats.interval(r, boot)[1:]),
            "spearman_drop": spearman(cells["drop_r"], cells["drop_a"]), "bands": bands}


# --------------------------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_files", nargs="+")
    ap.add_argument("--config", default="sim/config.yaml")
    ap.add_argument("--nodes", type=int, default=None)
    ap.add_argument("--layouts", default=None)
    ap.add_argument("--sets", type=int, default=None)
    ap.add_argument("--questions", type=int, default=None)
    ap.add_argument("--parallel", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    files = [Path(f) for f in a.run_files]
    header, df, _ = rep.load_runs(files)
    sc = header["scenario"]
    if sc["failures"].get("mode") is not None:
        raise SystemExit("RAG accuracy is computed for kill-set scenarios (healthy + failure sets)")
    cfg = load_config(a.config, subsample_of(header))
    llm, seed, k_ctx = cfg["llm"], cfg["seed"], cfg["llm"]["top_k_context"]
    data = ROOT / header["data"]
    df = select(df, a)

    chunks = pd.read_parquet(data / "chunks.parquet", columns=["chunk_id", "doc_id", "text"])
    texts, chunk_doc = chunks["text"].to_numpy(), chunks["doc_id"].to_numpy()
    doc_chunks = chunks.groupby("doc_id")["chunk_id"].apply(list).to_dict()
    test = pd.read_parquet(data / "test.parquet")
    topics, gold, labels = test["topic"].to_numpy(), test["gold_doc"].to_numpy(), test["answer"].to_numpy()
    questions, qids = test["question"].to_numpy(), test["qid"].to_numpy()
    df = rep.per_query_metrics(df, np.load(data / "ground_truth.npy"), chunk_doc, gold, sc["k"])

    df["ctx"] = [list(ids[:k_ctx]) for ids in df["ids"]]
    df["key"] = [key_of(llm, qids[q], ctx) for q, ctx in zip(df["q"], df["ctx"])]
    df["gold_in_ctx"] = [bool(len(c)) and bool((chunk_doc[np.asarray(c, dtype=np.int64)] == gold[q]).any())
                         for q, c in zip(df["q"], df["ctx"])]
    asked = np.array(sorted(df["q"].unique()))
    ref = {"none": {q: key_of(llm, qids[q], []) for q in asked},
           "gold": {q: key_of(llm, qids[q], doc_chunks[gold[q]]) for q in asked}}
    jobs = {key: (questions[q], ctx) for key, q, ctx in zip(df["key"], df["q"], df["ctx"])}
    for q in asked:
        jobs[ref["none"][q]] = (questions[q], [])
        jobs[ref["gold"][q]] = (questions[q], doc_chunks[gold[q]])

    n_sets = df.loc[df["phase"] == "failed"].groupby("layout")["kill_set"].nunique().to_dict()
    print(f"{sc['name']}: {len(asked)} questions, layouts {list(df['layout'].unique())}, failure sets {n_sets}, "
          f"{len(df)} logged retrievals, top-{k_ctx} chunks as context")
    cache = AnswerCache(ROOT / "results" / "rag" / data.name / "cache.jsonl")
    cache.path.parent.mkdir(parents=True, exist_ok=True)
    if a.dry_run:
        todo = sum(1 for key in jobs if key not in cache.answers)
        print(f"{len(jobs)} distinct prompts, {len(jobs) - todo} cached, {todo} to ask. Dry run: no LLM calls.")
        return
    cache.fill(jobs, llm, seed, texts, a.parallel or llm.get("parallel", 1))

    df["answer"] = df["key"].map(cache.answers)
    df["correct"] = (df["answer"] == labels[df["q"].to_numpy()]).astype(float)
    refs = {}
    for name, keys in ref.items():
        correct = np.array([cache.answers[keys[q]] == labels[q] for q in asked])
        refs[name] = {"accuracy": float(correct.mean()), "ci": wilson(int(correct.sum()), len(correct))}
    majority = pd.Series(labels[asked]).value_counts(normalize=True)
    refs["majority_class"] = {"accuracy": float(majority.iloc[0]), "label": str(majority.index[0])}
    invalid = float((df["answer"] == "invalid").mean())

    C = stats.resample_counts(topics)
    ci_acc = rep.confidence(df, topics, col="correct")
    ci_rec = rep.confidence(df, topics, col="recall")
    hyp = h5(df, topics, C)
    with_gold = df[df["gold_in_ctx"]]["correct"]
    without = df[~df["gold_in_ctx"]]["correct"]
    gold_ctx = {"with": {"accuracy": float(with_gold.mean()), "n": int(len(with_gold)),
                         "ci": wilson(int(with_gold.sum()), len(with_gold))},
                "without": {"accuracy": float(without.mean()), "n": int(len(without)),
                            "ci": wilson(int(without.sum()), len(without))}}

    # ------------------------------------------------------------------ report
    print(f"\nRAG accuracy, {llm['model']} (temperature {llm['temperature']}, top-{k_ctx} retrieved chunks), "
          f"{len(asked)} questions; invalid answers {invalid:.1%}")
    print(f"references: no context {refs['none']['accuracy']:.3f} [{refs['none']['ci'][0]:.3f}, "
          f"{refs['none']['ci'][1]:.3f}], gold abstract {refs['gold']['accuracy']:.3f} [{refs['gold']['ci'][0]:.3f}, "
          f"{refs['gold']['ci'][1]:.3f}], majority class '{refs['majority_class']['label']}' "
          f"{refs['majority_class']['accuracy']:.3f}")
    if ci_acc:
        print(f"\n{'layout':<16} {'healthy acc':>21} {'failed acc':>21} {'drop':>22} {'topic10 acc':>21} "
              f"{'worst acc':>21} | {'recall h/f':>13}")
        for L, x in ci_acc["layouts"].items():
            r = ci_rec["layouts"][L]
            print(f"{L:<16} {stats.fmt_ci(x['healthy']):>21} {stats.fmt_ci(x.get('failed', rep.NAN3)):>21} "
                  f"{stats.fmt_ci(x.get('loss', rep.NAN3), '+.3f'):>22} {stats.fmt_ci(x.get('topic_p10', rep.NAN3)):>21} "
                  f"{stats.fmt_ci(x.get('topic_worst', rep.NAN3)):>21} | "
                  f"{r['healthy'][0]:.3f}/{r.get('failed', rep.NAN3)[0]:.3f}")
        print("paired differences in accuracy (same questions):")
        for pair, x in ci_acc["pairs"].items():
            a_, b_ = pair.split("-", 1)
            print(f"  {a_ + ' - ' + b_:<30} failed {stats.fmt_ci(x.get('failed', rep.NAN3), '+.3f'):<25} "
                  f"topic10 {stats.fmt_ci(x.get('topic_p10', rep.NAN3), '+.3f'):<25} "
                  f"worst {stats.fmt_ci(x.get('topic_worst', rep.NAN3), '+.3f')}")
        print(f"(intervals: bootstrap over questions, stratified by topic, {ci_acc['n_boot']} resamples; topic "
              f"accuracy rests on ~{len(asked) / max(1, stats.topic_matrix(topics[asked], rep.BACKGROUND).shape[1]):.0f}"
              f" questions per topic, so it is coarse)")
    if hyp:
        lo, hi = hyp["pearson_drop_ci"]
        print(f"\nH5: does accuracy follow recall? Per-topic drops under failure, {hyp['cells']} cells "
              f"(layout x failure set x topic): Pearson r = {hyp['pearson_drop']:.2f} [{lo:.2f}, {hi:.2f}], "
              f"Spearman = {hyp['spearman_drop']:.2f}")
        print(f"{'topic recall under failure':>28} {'cells':>6} {'topic accuracy':>15}")
        for b in hyp["bands"]:
            lo_b, hi_b = b["recall_band"]
            print(f"{f'{lo_b:.1f} - {hi_b:.1f}':>28} {b['cells']:>6} {rep._fmt(b['accuracy'], '.3f', 15)}")
        print(f"{'(no-context floor)':>28} {'':>6} {refs['none']['accuracy']:>15.3f}")
    w, wo = gold_ctx["with"], gold_ctx["without"]
    print(f"\ngold abstract among the context chunks: accuracy {w['accuracy']:.3f} (n={w['n']}) vs without "
          f"{wo['accuracy']:.3f} (n={wo['n']})")

    out_dir = files[-1].parent
    cols = ["layout", "phase", "kill_set", "q", "answer", "correct", "recall", "gold_in_ctx"]
    with (out_dir / "rag_answers.jsonl").open("w", encoding="utf-8") as fh:
        for rec in df[cols].to_dict("records"):
            rec["qid"] = int(qids[rec["q"]])
            fh.write(json.dumps(rec, default=lambda v: list(v) if isinstance(v, tuple) else float(v)) + "\n")
    summary = {"scenario": sc["name"], "model": llm["model"], "num_ctx": llm.get("num_ctx"), "top_k_context": k_ctx,
               "questions": int(len(asked)), "failure_sets": n_sets, "invalid": invalid, "references": refs,
               "accuracy_ci": ci_acc, "recall_ci": ci_rec, "h5": hyp, "gold_in_context": gold_ctx}
    (out_dir / "rag_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(f"-> {out_dir / 'rag_summary.json'}")


if __name__ == "__main__":
    main()
