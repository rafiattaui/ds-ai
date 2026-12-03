"""Export invariants on synthetic data: index files hold exactly the vectors the layout says, and the
HNSW indexes return the right ids. No PubMedQA download needed."""

import numpy as np

from prep import indexes
from prep.export import build_files
from prep.placement import place, place_hybrid
from prep.sharding import Shards


def _toy(n=600, d=16, S=6, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, d)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v, Shards("semantic", rng.integers(0, S, n), None)


HNSW = {"M": 8, "ef_construction": 40, "ef_search": 64}


def _stored_ids(out, files):
    return np.concatenate([faiss_ids(out / f) for f in files])


def faiss_ids(path):
    import faiss

    idx = faiss.read_index(str(path))
    return faiss.vector_to_array(idx.id_map)


def test_hybrid_files_cover_every_vector_and_skip_home(tmp_path):
    v, sh = _toy()
    N = 4
    r = np.array([2, 2, 1, 2, 3, 1])  # mix: primary only, striped backup, backup + extra replica
    pl, stripe = place_hybrid(sh.assign, r, sh.sizes, N)
    pieces = build_files(tmp_path, v, sh, pl.nodes, stripe, HNSW)

    for s in range(sh.S):
        ids = np.flatnonzero(sh.assign == s)
        assert np.array_equal(np.sort(faiss_ids(tmp_path / f"shards/s{s:03d}.faiss")), ids)
        if r[s] >= 2:
            got = _stored_ids(tmp_path, [p["file"] for p in pieces[s]])
            assert np.array_equal(np.sort(got), ids)  # pieces partition the shard exactly
            assert pl.nodes[s][0] not in {p["node"] for p in pieces[s]}  # never on the home node
            assert sum(p["size"] for p in pieces[s]) == len(ids)
        else:
            assert s not in pieces
        assert len(pl.nodes[s]) == (r[s] - 1 if r[s] >= 3 else 1)  # full copies


def test_replica_layout_has_no_pieces(tmp_path):
    v, sh = _toy()
    pl = place(np.full(sh.S, 2), sh.sizes, 4)
    assert build_files(tmp_path, v, sh, pl.nodes, None, HNSW) == {}


def test_hnsw_returns_global_ids_and_merge_dedups():
    v, _ = _toy(n=300)
    ids = np.arange(1000, 1300)
    idx = indexes.build(v, ids, **HNSW)
    D, I = indexes.search(idx, v[:5], 3)
    assert (I[:, 0] == ids[:5]).all()  # each vector is its own nearest neighbour
    s, i = indexes.merge_topk([D[0], D[0]], [I[0], I[0]], 3)  # same results from two replicas
    assert len(i) == 3 and len(set(i.tolist())) == 3


def test_empty_index_search():
    idx = indexes.build(np.zeros((0, 4), np.float32), np.zeros(0, np.int64), **HNSW)
    D, I = indexes.search(idx, np.ones((2, 4), np.float32), 3)
    assert (I == -1).all()
