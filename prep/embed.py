"""Sentence-transformer embeddings: L2-normalised float32, so dot product = cosine."""

from __future__ import annotations

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(cfg: dict) -> SentenceTransformer:
    ecfg = cfg["embed"]
    model = SentenceTransformer(ecfg["model"], device=pick_device(ecfg["device"]))
    model.max_seq_length = ecfg["max_tokens"]
    return model


def token_counter(model: SentenceTransformer):
    tok = model.tokenizer
    # verbose=False: over-length texts are expected here (that's what we're measuring), so skip the warning.
    return lambda text: len(tok(text, add_special_tokens=True, truncation=False, verbose=False)["input_ids"])


def encode(model: SentenceTransformer, texts: list[str], batch_size: int, prompt: str = "") -> np.ndarray:
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        prompt=prompt or None,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    return vecs.astype(np.float32, copy=False)
