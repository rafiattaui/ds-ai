"""Build the corpus, test set and warm-up set from PubMedQA.

Corpus  = every pqa_labeled abstract (so test gold passages are retrievable) + pqa_artificial abstracts.
Test    = the 1,000 pqa_labeled questions (yes/no/maybe, known gold abstract).
Warm-up = questions sampled from pqa_artificial docs in the corpus; used only to measure w_s / u_s.

Topic of a doc = its most frequent MeSH term after dropping generic tags (MeSH lists are alphabetical,
so the first term is usually "Adult"/"Aged"). Topics are independent of the shards, so Zipf skew and
worst-topic recall are not defined by the thing being optimised.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Callable

import numpy as np
import pandas as pd
from datasets import load_dataset

NO_TOPIC = "(none)"

# Demographic / study-design check tags that say nothing about the subject.
GENERIC_MESH = {
    "Humans", "Animals", "Male", "Female", "Adult", "Aged", "Middle Aged", "Young Adult", "Adolescent",
    "Child", "Child, Preschool", "Infant", "Infant, Newborn", "Aged, 80 and over", "Pregnancy",
    "Retrospective Studies", "Prospective Studies", "Follow-Up Studies", "Cohort Studies",
    "Cross-Sectional Studies", "Treatment Outcome", "Risk Factors", "Time Factors", "Questionnaires",
    "Surveys and Questionnaires", "Case-Control Studies", "Reproducibility of Results",
    "Sensitivity and Specificity", "Prognosis", "Incidence", "Prevalence", "Mice", "Rats",
}

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _doc_rows(ds, source: str) -> list[dict]:
    return [
        {
            "doc_id": int(row["pubid"]),
            "text": "\n".join(row["context"]["contexts"]),
            "meshes": list(row["context"]["meshes"]),
            "question": row["question"],
            "answer": row["final_decision"],
            "source": source,
        }
        for row in ds
    ]


OTHER_TOPIC = "(other)"


def assign_topics(meshes: list[list[str]], max_df: float, top_n: int) -> list[str]:
    """Coarse topic per doc.

    Vocabulary = the top_n most frequent MeSH terms that are not generic and appear in at most max_df
    of docs. Each doc gets the most frequent vocabulary term it carries; docs with none get "(other)",
    docs with no MeSH terms at all get "(none)". A small fixed vocabulary keeps topics large enough for
    Zipf skew and worst-topic recall to be meaningful.
    """
    df = Counter(t for ms in meshes for t in set(ms))
    limit = max_df * len(meshes)
    ranked = sorted((t for t in df if t not in GENERIC_MESH and df[t] <= limit), key=lambda t: (-df[t], t))
    vocab = set(ranked[:top_n])
    topics = []
    for ms in meshes:
        if not ms:
            topics.append(NO_TOPIC)
            continue
        cands = [t for t in ms if t in vocab]
        topics.append(max(cands, key=lambda t: (df[t], t)) if cands else OTHER_TOPIC)
    return topics


def split_text(text: str, count_tokens: Callable[[str], int], max_tokens: int) -> list[str]:
    """Split on sentence boundaries into pieces of at most max_tokens. Most abstracts stay whole."""
    if count_tokens(text) <= max_tokens:
        return [text]
    pieces, cur = [], ""
    for sent in _SENTENCE_END.split(text):
        cand = f"{cur} {sent}".strip()
        if cur and count_tokens(cand) > max_tokens:
            pieces.append(cur)
            cur = sent
        else:
            cur = cand
    if cur:
        pieces.append(cur)
    return pieces


def build(cfg: dict, rng: np.random.Generator, count_tokens: Callable[[str], int]):
    """Return (chunks, test, warmup) DataFrames."""
    dcfg = cfg["data"]
    labeled = _doc_rows(load_dataset(dcfg["dataset"], "pqa_labeled", split="train"), "labeled")
    artificial = _doc_rows(load_dataset(dcfg["dataset"], "pqa_artificial", split="train"), "artificial")
    artificial.sort(key=lambda d: d["doc_id"])

    if dcfg.get("subsample"):
        keep = np.sort(rng.choice(len(artificial), size=dcfg["subsample"], replace=False))
        artificial = [artificial[i] for i in keep]

    docs = labeled + artificial
    topics = assign_topics([d["meshes"] for d in docs], dcfg["topic_max_df"], dcfg["topic_top_n"])
    for d, t in zip(docs, topics):
        d["topic"] = t
    topic_of = {d["doc_id"]: d["topic"] for d in docs}

    chunk_rows = []
    for d in docs:
        for piece in split_text(d["text"], count_tokens, cfg["embed"]["max_tokens"]):
            chunk_rows.append({"doc_id": d["doc_id"], "text": piece, "topic": d["topic"], "source": d["source"]})
    chunks = pd.DataFrame(chunk_rows)
    chunks.insert(0, "chunk_id", np.arange(len(chunks), dtype=np.int64))

    test = pd.DataFrame(
        {
            "qid": [d["doc_id"] for d in labeled],
            "question": [d["question"] for d in labeled],
            "answer": [d["answer"] for d in labeled],
            "gold_doc": [d["doc_id"] for d in labeled],
            "topic": [topic_of[d["doc_id"]] for d in labeled],
        }
    )

    n_warm = min(dcfg["n_warmup"], len(artificial))
    pick = np.sort(rng.choice(len(artificial), size=n_warm, replace=False))
    warm_docs = [artificial[i] for i in pick]
    warmup = pd.DataFrame(
        {
            "qid": [d["doc_id"] for d in warm_docs],
            "question": [d["question"] for d in warm_docs],
            "gold_doc": [d["doc_id"] for d in warm_docs],
            "topic": [topic_of[d["doc_id"]] for d in warm_docs],
        }
    )
    assert not set(test["question"]) & set(warmup["question"]), "warm-up must not contain test questions"
    return chunks, test, warmup
