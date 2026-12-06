"""Binary encoding for moving vectors between nodes during self-healing (numpy only, no FAISS).

JSON would cost ~10x the bytes for float32 vectors; a compressed-free .npz keeps transfers honest and fast.
"""

from __future__ import annotations

import io

import numpy as np


def pack(ids: np.ndarray, vectors: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, ids=np.asarray(ids, dtype=np.int64), vectors=np.asarray(vectors, dtype=np.float32))
    return buf.getvalue()


def unpack(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(io.BytesIO(data), allow_pickle=False)
    return z["ids"], z["vectors"]
