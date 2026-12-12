"""H5: RAG answer accuracy from a scenario's logged retrievals, healthy and under failure.

    uv run python analysis/rag_accuracy.py results/scenarios/scale/full/<timestamp>/run.jsonl --nodes 8
    uv run python analysis/rag_accuracy.py <run1.jsonl> <run2.jsonl>      # runs of one scenario, combined
Options: --nodes N (one node count of a scaling run)  --layouts hash,hybrid  --sets 20 (seeded subset of the
         failure sets, the same for every layout)  --questions 500 (seeded subset)  --dead 2 (only the failure
         sets with that many dead nodes)  --parallel 4  --llm-url http://localhost:11435  --dry-run
         --temperature 0.7  --llm-seed 1 (sampling temperature and seed; defaults: config llm.temperature, seed)

Temperature and seed. At temperature 0 the model always takes its most likely answer, so the seed does not
matter and one run is enough. Above 0 it samples, so a temperature is run with several seeds to see the spread.
Every prompt gets its own sampling seed, derived from the run seed and the prompt (prompt_seed): with one seed
for all prompts, every prompt of a run would get the same random draw, and a run would be one draw, not one
draw per prompt. Answers above temperature 0 are cached separately per temperature and seed,
and the output files get a suffix (rag_summary_t0.7_s1.json), so runs never overwrite or reuse each other.
analysis/temperature_report.py puts the runs side by side.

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
Runs with several kill counts (`kill: [1, 2, 3]`) are reported per number of dead nodes.

Spread over failure sets: layouts with the same storage lose about the same amount of data on average, so
their MEAN accuracy under failure is nearly equal by construction. What differs is how the loss is spread, so
the report also gives, per layout: the worst failure set's accuracy, the standard deviation across sets, the
largest drop, the share of sets dropping more than BIG_DROP, the lowest gold-abstract rate over sets, and the
share of (set, question) pairs with recall <= BLACKOUT, with paired differences in worst-set accuracy.

Asking the LLM (the slow part)
- Prompts are asked question by question, each question's contexts in sorted order, one worker per question:
  consecutive prompts then share their leading chunks, which the server's prompt cache reuses.
- `parallel` workers; useful only up to the number of slots the Ollama server offers (OLLAMA_NUM_PARALLEL).
- It never overloads the machine or the server: a failed or timed-out request is retried with a growing
  pause and halves the number of workers (they grow back after a run of successes); if free memory falls
  below --min-free-gb it drops to one worker, below half of that it pauses until memory is back. After
  MAX_ATTEMPTS failures of one prompt it stops cleanly. Every answer is written to the cache at once, so a
  stopped run resumes where it was.
- Progress: one line every --progress-s seconds (done / total, rate now and on average, time elapsed and
  left, workers, retries, free memory), flushed at once so it shows in a terminal, a pipe and a log.
Writes rag_summary.json and rag_answers.jsonl next to the (last) run file.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
import zlib
from collections import deque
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
BIG_DROP = 0.05     # a failure set "hurts" when accuracy drops by more than this
BLACKOUT = 0.2      # a query is blacked out when it keeps at most this share of its true top-k
MAX_ATTEMPTS = 6    # per prompt, before the run stops
GROW_AFTER = 200    # successes in a row before a worker is added back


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
    if a.dead:
        df = df[(df["phase"] == "healthy") | (df["kill_set"].map(len) == a.dead)]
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


def clock(seconds: float) -> str:
    s = int(max(0, seconds))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def free_gb() -> float:
    """Memory available to new work (Linux); infinite where it cannot be read."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576
    except OSError:
        pass
    return float("inf")


class AnswerCache:
    def __init__(self, path: Path):
        self.path, self.answers = path, {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:  # a line cut off when an earlier run was killed mid-write
                    continue
                self.answers[rec["key"]] = rec["answer"]

    def fill(self, jobs: dict[str, tuple[str, list[int]]], llm: dict, seed: int, texts, parallel: int,
             progress_s: float = 15.0, min_free_gb: float = 6.0, ask_fn=ask, backoff: float = 2.0) -> None:
        """Ask the LLM for every prompt not yet cached (see the module docstring: order, limits, progress)."""
        todo = [k for k in jobs if k not in self.answers]
        print(f"{len(jobs)} distinct prompts, {len(jobs) - len(todo)} cached, asking {llm['model']} at {llm['url']} "
              f"for {len(todo)} (up to {parallel} at a time)")
        if not todo:
            return
        by_question: dict[str, list[str]] = {}
        for k in todo:
            by_question.setdefault(jobs[k][0], []).append(k)
        groups = deque(sorted(v, key=lambda k: [int(c) for c in jobs[k][1]]) for v in by_question.values())

        lock = threading.Lock()
        state = {"done": 0, "retries": 0, "limit": parallel, "cap": parallel, "active": 0, "streak": 0, "fatal": None}
        stop = threading.Event()

        def worker(client: httpx.Client, fh) -> None:
            while not stop.is_set():
                with lock:
                    if not groups:
                        return
                    keys = groups.popleft()
                for k in keys:
                    attempt = 0
                    while True:
                        while not stop.is_set():  # at most `limit` requests in flight, whoever sends them
                            with lock:
                                if state["active"] < state["limit"]:
                                    state["active"] += 1
                                    break
                            time.sleep(0.05)
                        if stop.is_set():
                            return
                        try:
                            answer = ask_fn(client, llm, prompt_seed(llm, seed, k), prompt(jobs[k][0], [texts[c] for c in jobs[k][1]]))
                            with lock:
                                state["active"] -= 1
                            break
                        except (httpx.HTTPError, OSError) as e:
                            attempt += 1
                            with lock:
                                state["active"] -= 1
                                state["retries"] += 1
                                state["streak"] = 0
                                state["limit"] = max(1, state["limit"] // 2)
                                if attempt >= MAX_ATTEMPTS:
                                    state["fatal"] = f"{type(e).__name__}: {e}"
                                    stop.set()
                                    return
                            pause = min(60.0, backoff ** attempt)
                            print(f"  request failed ({type(e).__name__}: {str(e)[:120]}); attempt {attempt}/"
                                  f"{MAX_ATTEMPTS}, workers now {state['limit']}, retrying in {pause:.0f}s", flush=True)
                            stop.wait(pause)
                    with lock:
                        if fh.closed:  # the run was stopped while this request was in flight
                            return
                        self.answers[k] = answer
                        fh.write(json.dumps({"key": k, "answer": answer}) + "\n")
                        fh.flush()  # every answer is on disk at once: a killed run loses nothing
                        state["done"] += 1
                        state["streak"] += 1
                        if state["streak"] >= GROW_AFTER and state["limit"] < state["cap"]:
                            state["limit"] += 1
                            state["streak"] = 0

        t0 = last_t = time.time()
        last_n = 0
        with httpx.Client(timeout=llm["timeout_s"]) as client, self.path.open("a", encoding="utf-8") as fh:
            threads = [threading.Thread(target=worker, args=(client, fh), daemon=True) for _ in range(parallel)]
            for t in threads:
                t.start()
            try:
                while any(t.is_alive() for t in threads):
                    tick = time.time() + progress_s
                    while time.time() < tick and not stop.is_set() and any(t.is_alive() for t in threads):
                        time.sleep(min(0.5, progress_s))
                    free = free_gb()
                    with lock:
                        if free < min_free_gb / 2:
                            state["cap"] = state["limit"] = 0
                        elif free < min_free_gb:
                            state["cap"] = state["limit"] = 1
                        elif state["cap"] < parallel:  # memory is back
                            state["cap"] = parallel
                            state["limit"] = max(1, state["limit"])
                        n, limit, retries = state["done"], state["limit"], state["retries"]
                    now = time.time()
                    rate, avg = (n - last_n) / max(now - last_t, 1e-9), n / max(now - t0, 1e-9)
                    last_t, last_n = now, n
                    eta = clock((len(todo) - n) / avg) if avg > 0 else "?"
                    note = "" if limit else "  PAUSED: memory is short"
                    print(f"  {n}/{len(todo)} ({n / len(todo):.1%})  {rate:.2f}/s now, {avg:.2f}/s avg  "
                          f"elapsed {clock(now - t0)}  left ~{eta}  workers {limit}/{parallel}  retries {retries}  "
                          f"free {free:.0f} GB{note}", flush=True)
            except KeyboardInterrupt:
                stop.set()
                print(f"  interrupted: {state['done']} answers saved in {self.path}; run again to continue", flush=True)
                raise
            finally:
                stop.set()
                for t in threads:
                    t.join(timeout=10)
        if state["fatal"]:
            raise SystemExit(f"stopped after {MAX_ATTEMPTS} failed attempts at one prompt ({state['fatal']}). "
                             f"{state['done']} new answers are saved in {self.path}; run the same command again to "
                             f"continue once the LLM server answers.")
        print(f"  asked {state['done']} prompts in {clock(time.time() - t0)} "
              f"({state['done'] / max(time.time() - t0, 1e-9):.2f}/s, {state['retries']} retries)", flush=True)


def key_of(llm: dict, qid: int, ids) -> str:
    """Cache key of one prompt. At temperature 0 the answer does not depend on the seed, and the key is the one
    earlier runs used (their cached answers stay valid). Above 0 the temperature and the seed are part of it, so
    runs at different temperatures or seeds never reuse each other's answers."""
    key = f"{llm['model']}|ctx{llm.get('num_ctx') or 'default'}|{qid}|{','.join(str(int(i)) for i in ids)}"
    t = float(llm.get("temperature") or 0)
    return key if t == 0 else f"{key}|t{t:g}|ps{int(llm.get('seed', 0))}"  # ps: per-prompt seeds (prompt_seed)


def prompt_seed(llm: dict, seed: int, key: str) -> int:
    """Sampling seed of one prompt. Above temperature 0 it is derived from the prompt's cache key, which holds
    the question, the context, the temperature and the run seed: prompts draw independently of each other, and
    asking the same prompt again in the same run gives the same answer. At temperature 0 nothing is drawn."""
    if float(llm.get("temperature") or 0) == 0:
        return seed
    return zlib.crc32(key.encode()) % (2**31 - 1) + 1


def run_tag(llm: dict) -> str:
    """Suffix of the output files: empty at temperature 0, e.g. '_t0.7_s1' otherwise."""
    t = float(llm.get("temperature") or 0)
    return "" if t == 0 else f"_t{t:g}_s{int(llm.get('seed', 0))}"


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


# --------------------------------------------------------------------------------------------- spread over sets


def set_spread(df: pd.DataFrame, topics: np.ndarray, C: np.ndarray) -> dict:
    """Per layout: answer accuracy per failure set (not only its mean over sets), with bootstrap intervals for
    the worst set and paired differences in worst-set accuracy between layouts (later layout minus earlier)."""
    n = len(topics)
    out, reps = {"layouts": {}, "pairs": {}, "big_drop": BIG_DROP, "blackout": BLACKOUT}, {}
    for L, g in df.groupby("layout", sort=False):
        M = stats.kill_matrices(g, "correct", n)
        if not len(M["F"]):
            continue
        w = M["w"]
        acc, healthy = M["F"] @ w / w.sum(), float(M["h"] @ w / w.sum())
        WC = C * w                                              # (resamples, questions)
        acc_b = (M["F"] @ WC.T) / WC.sum(axis=1)                # (sets, resamples)
        healthy_b = (WC @ M["h"]) / WC.sum(axis=1)
        reps[L] = acc_b.min(axis=0)
        failed = g[g["phase"] == "failed"]
        out["layouts"][L] = {
            "sets": int(len(acc)), "healthy": healthy, "mean": float(acc.mean()),
            "worst_set": stats.interval(float(acc.min()), reps[L]),
            "largest_drop": stats.interval(healthy - float(acc.min()), healthy_b - reps[L]),
            "sd_sets": float(acc.std(ddof=1)) if len(acc) > 1 else 0.0,
            "sets_big_drop": float(((healthy - acc) > BIG_DROP).mean()),
            "gold_min_set": float(failed.groupby("kill_set")["gold_in_ctx"].mean().min()),
            "blackout": float((failed["recall"] <= BLACKOUT).mean()),
        }
    names = list(out["layouts"])[::-1]
    for i, A in enumerate(names):
        for B in names[i + 1:]:
            est = out["layouts"][A]["worst_set"][0] - out["layouts"][B]["worst_set"][0]
            out["pairs"][f"{A}-{B}"] = stats.interval(est, reps[A] - reps[B])
    return out


def print_spread(sp: dict) -> None:
    print(f"\nSpread over failure sets (drop = healthy accuracy - the set's accuracy; blackout = recall <= "
          f"{sp['blackout']:g})")
    over = f"sets > {sp['big_drop']:g}"
    print(f"{'layout':<16} {'sets':>5} {'mean acc':>9} {'worst set':>21} {'SD':>6} {'largest drop':>22} "
          f"{over:>12} {'min gold':>9} {'blackouts':>10}")
    for L, x in sp["layouts"].items():
        print(f"{L:<16} {x['sets']:>5} {x['mean']:>9.3f} {stats.fmt_ci(x['worst_set']):>21} {x['sd_sets']:>6.3f} "
              f"{stats.fmt_ci(x['largest_drop'], '+.3f'):>22} {x['sets_big_drop']:>12.1%} {x['gold_min_set']:>9.3f} "
              f"{x['blackout']:>10.1%}")
    if sp["pairs"]:
        print("paired differences in worst-set accuracy (same questions):")
        for pair, x in sp["pairs"].items():
            a_, b_ = pair.split("-", 1)
            print(f"  {a_ + ' - ' + b_:<30} {stats.fmt_ci(x, '+.3f')}")


# --------------------------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_files", nargs="+")
    ap.add_argument("--config", default="sim/config.yaml")
    ap.add_argument("--nodes", type=int, default=None)
    ap.add_argument("--layouts", default=None)
    ap.add_argument("--sets", type=int, default=None)
    ap.add_argument("--questions", type=int, default=None)
    ap.add_argument("--dead", type=int, default=None, help="only the failure sets with this many dead nodes")
    ap.add_argument("--parallel", type=int, default=None, help="concurrent LLM requests (default: config llm.parallel)")
    ap.add_argument("--llm-url", default=None, help="Ollama server to ask (default: config llm.url)")
    ap.add_argument("--progress-s", type=float, default=15.0, help="seconds between progress lines")
    ap.add_argument("--min-free-gb", type=float, default=6.0,
                    help="below this much free memory, one request at a time; below half of it, pause")
    ap.add_argument("--temperature", type=float, default=None, help="sampling temperature (default: config)")
    ap.add_argument("--llm-seed", type=int, default=None, help="sampling seed of the LLM (default: config seed)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # every line shows at once, also through a pipe or tee

    files = [Path(f) for f in a.run_files]
    t_load = time.time()
    print(f"reading {', '.join(str(f) for f in files)} ...")
    header, df, _ = rep.load_runs(files)
    print(f"  {len(df)} logged queries in {time.time() - t_load:.0f}s; selecting and scoring retrievals ...")
    sc = header["scenario"]
    if sc["failures"].get("mode") is not None:
        raise SystemExit("RAG accuracy is computed for kill-set scenarios (healthy + failure sets)")
    cfg = load_config(a.config, subsample_of(header))
    llm, seed, k_ctx = dict(cfg["llm"]), cfg["seed"], cfg["llm"]["top_k_context"]
    if a.llm_url:
        llm["url"] = a.llm_url.rstrip("/")
    if a.temperature is not None:
        llm["temperature"] = a.temperature
    if a.llm_seed is not None:
        seed = a.llm_seed  # only the LLM's sampling; question and set subsets keep their own fixed seeds
    llm["seed"] = seed  # part of the cache key above temperature 0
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
        print(f"{len(jobs)} distinct prompts, {len(jobs) - todo} cached, {todo} to ask (roughly "
              f"{clock(todo / 1.9)} to {clock(todo / 1.4)} at the 1.4-1.9 prompts/s measured on the GB10). "
              f"Dry run: no LLM calls.")
        return
    cache.fill(jobs, llm, seed, texts, a.parallel or llm.get("parallel", 1), a.progress_s, a.min_free_gb)
    print("scoring answers and bootstrapping ...")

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
    dead = df["kill_set"].map(len)
    counts = sorted(int(k) for k in dead[df["phase"] == "failed"].unique())
    blocks = {}  # one report per number of dead nodes (a single one for ordinary kill-set runs)
    for kd in counts:
        sub = df[(df["phase"] == "healthy") | (dead == kd)] if len(counts) > 1 else df
        blocks[kd] = {"accuracy_ci": rep.confidence(sub, topics, col="correct"),
                      "recall_ci": rep.confidence(sub, topics, col="recall"), "spread": set_spread(sub, topics, C)}
    hyp = h5(df, topics, C)
    with_gold = df[df["gold_in_ctx"]]["correct"]
    without = df[~df["gold_in_ctx"]]["correct"]
    gold_ctx = {"with": {"accuracy": float(with_gold.mean()), "n": int(len(with_gold)),
                         "ci": wilson(int(with_gold.sum()), len(with_gold))},
                "without": {"accuracy": float(without.mean()), "n": int(len(without)),
                            "ci": wilson(int(without.sum()), len(without))}}

    # ------------------------------------------------------------------ report
    print(f"\nRAG accuracy, {llm['model']} (temperature {llm['temperature']:g}, seed {seed}, top-{k_ctx} retrieved "
          f"chunks), {len(asked)} questions; invalid answers {invalid:.1%}")
    print(f"references: no context {refs['none']['accuracy']:.3f} [{refs['none']['ci'][0]:.3f}, "
          f"{refs['none']['ci'][1]:.3f}], gold abstract {refs['gold']['accuracy']:.3f} [{refs['gold']['ci'][0]:.3f}, "
          f"{refs['gold']['ci'][1]:.3f}], majority class '{refs['majority_class']['label']}' "
          f"{refs['majority_class']['accuracy']:.3f}")
    for kd, blk in blocks.items():
        ci_acc, ci_rec, n_boot = blk["accuracy_ci"], blk["recall_ci"], blk["accuracy_ci"]["n_boot"]
        if len(blocks) > 1:
            print(f"\n---- {kd} of {sc['nodes']} nodes dead ({max(x['sets'] for x in blk['spread']['layouts'].values())}"
                  f" failure sets per layout)")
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
        print_spread(blk["spread"])
    if blocks:
        print(f"(intervals: bootstrap over questions, stratified by topic, {n_boot} resamples; topic "
              f"accuracy rests on ~{len(asked) / max(1, stats.topic_matrix(topics[asked], rep.BACKGROUND).shape[1]):.0f}"
              f" questions per topic, so it is coarse; the worst set is a minimum over sets, so its own interval is "
              f"rough and the paired differences are the robust comparison)")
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
    tag = run_tag(llm)
    with (out_dir / f"rag_answers{tag}.jsonl").open("w", encoding="utf-8") as fh:
        for rec in df[cols].to_dict("records"):
            rec["qid"] = int(qids[rec["q"]])
            fh.write(json.dumps(rec, default=lambda v: list(v) if isinstance(v, tuple) else float(v)) + "\n")
    summary = {"scenario": sc["name"], "model": llm["model"], "temperature": float(llm["temperature"]), "seed": seed,
               "num_ctx": llm.get("num_ctx"), "top_k_context": k_ctx,
               "questions": int(len(asked)), "failure_sets": n_sets, "invalid": invalid, "references": refs,
               "h5": hyp, "gold_in_context": gold_ctx, "dead": sorted(int(kd) for kd in blocks)}
    if len(blocks) == 1:  # the layout of earlier summaries, plus the spread
        summary.update(next(iter(blocks.values())))
    else:
        summary["per_dead"] = {str(kd): blk for kd, blk in blocks.items()}
    (out_dir / f"rag_summary{tag}.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(f"-> {out_dir / f'rag_summary{tag}.json'}")


if __name__ == "__main__":
    main()
