"""rag_accuracy: asking the LLM survives failures and resumes; the spread over failure sets is computed right."""

import json
import sys
import threading
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
import rag_accuracy as rag  # noqa: E402

from analysis import stats  # noqa: E402

LLM = {"model": "m", "url": "http://x", "timeout_s": 1}
TEXTS = [f"chunk {i}" for i in range(10)]


def make_jobs(n_questions=6, per_question=5):
    return {f"q{q}|{v}": (f"question {q}", [q, v]) for q in range(n_questions) for v in range(per_question)}


def test_fill_answers_everything_groups_by_question_and_caches(tmp_path, capsys):
    jobs, seen, lock = make_jobs(), [], threading.Lock()

    def ask(client, llm, seed, text):
        with lock:
            seen.append((threading.get_ident(), text))
        return "yes"

    cache = rag.AnswerCache(tmp_path / "cache.jsonl")
    cache.fill(jobs, LLM, 0, TEXTS, parallel=3, progress_s=0.05, ask_fn=ask)
    assert set(cache.answers) == set(jobs)
    by_thread = {}
    for ident, text in seen:
        by_thread.setdefault(ident, []).append(text.split("Question: ")[1].split("\n")[0])
    for qs in by_thread.values():  # one worker asks a whole question before the next one
        assert [q for i, q in enumerate(qs) if i == 0 or qs[i - 1] != q] == list(dict.fromkeys(qs))
    again = rag.AnswerCache(tmp_path / "cache.jsonl")  # a second run asks nothing
    again.fill(jobs, LLM, 0, TEXTS, parallel=3, ask_fn=lambda *a: pytest.fail("asked a cached prompt"))
    assert again.answers == cache.answers and "30 cached" in capsys.readouterr().out


def test_fill_retries_and_throttles_after_failures(tmp_path, capsys):
    jobs, calls, lock = make_jobs(), [0], threading.Lock()

    def flaky(client, llm, seed, text):
        with lock:
            calls[0] += 1
            if calls[0] in (2, 3, 7):
                raise httpx.ReadTimeout("slow")
        return "no"

    cache = rag.AnswerCache(tmp_path / "cache.jsonl")
    cache.fill(jobs, LLM, 0, TEXTS, parallel=4, progress_s=0.05, ask_fn=flaky, backoff=0.01)
    out = capsys.readouterr().out
    assert set(cache.answers) == set(jobs) and "request failed" in out and "3 retries" in out
    lines = (tmp_path / "cache.jsonl").read_text().splitlines()
    assert len(lines) == len(jobs) and all(json.loads(x)["answer"] == "no" for x in lines)


def test_fill_stops_cleanly_when_the_server_stays_down_and_keeps_what_it_has(tmp_path):
    jobs, calls, lock = make_jobs(), [0], threading.Lock()

    def dies(client, llm, seed, text):
        with lock:
            calls[0] += 1
            if calls[0] > 4:
                raise httpx.ConnectError("refused")
        return "maybe"

    cache = rag.AnswerCache(tmp_path / "cache.jsonl")
    with pytest.raises(SystemExit, match="run the same command again"):
        cache.fill(jobs, LLM, 0, TEXTS, parallel=2, progress_s=0.05, ask_fn=dies, backoff=0.01)
    saved = rag.AnswerCache(tmp_path / "cache.jsonl").answers
    assert len(saved) == 4 and calls[0] < 4 + 2 * rag.MAX_ATTEMPTS + 2  # no hammering of a dead server


def test_cache_ignores_a_line_cut_off_by_a_kill(tmp_path):
    p = tmp_path / "cache.jsonl"
    p.write_text('{"key": "a", "answer": "yes"}\n{"key": "b", "ans')
    assert rag.AnswerCache(p).answers == {"a": "yes"}


def test_set_spread_finds_the_worst_set_and_pairs():
    n = 40
    topics = np.array(["t0", "t1"] * (n // 2))
    rows = []
    for layout, bad in (("semantic", {(0, 1): 20}), ("hybrid", {(0, 1): 6, (2, 3): 6})):
        for q in range(n):
            rows.append({"layout": layout, "phase": "healthy", "kill_set": (), "q": q, "correct": 1.0, "recall": 1.0,
                         "gold_in_ctx": True})
            for ks in ((0, 1), (2, 3)):
                wrong = q < bad.get(ks, 0)
                rows.append({"layout": layout, "phase": "failed", "kill_set": ks, "q": q, "correct": float(not wrong),
                             "recall": 0.0 if wrong else 1.0, "gold_in_ctx": not wrong})
    sp = rag.set_spread(pd.DataFrame(rows), topics, stats.resample_counts(topics, n_boot=200))
    sem, hyb = sp["layouts"]["semantic"], sp["layouts"]["hybrid"]
    assert sem["sets"] == hyb["sets"] == 2
    assert sem["mean"] == pytest.approx(0.75) and hyb["mean"] == pytest.approx(0.85)
    assert sem["worst_set"][0] == pytest.approx(0.5) and hyb["worst_set"][0] == pytest.approx(0.85)
    assert sem["sets_big_drop"] == 0.5 and hyb["sets_big_drop"] == 1.0
    assert sem["blackout"] == pytest.approx(0.25) and sem["gold_min_set"] == pytest.approx(0.5)
    est, lo, hi = sp["pairs"]["hybrid-semantic"]
    assert est == pytest.approx(0.35) and lo < est < hi and lo > 0
