# Topic-Resilient Semantic Sharding for Distributed RAG

A distributed vector-search system for retrieval-augmented generation (RAG). It keeps the speed of
**semantic sharding** while avoiding its main weakness: losing whole topics when servers fail.

---

## The idea in one minute

A RAG system answers a question by first finding the most relevant text chunks, then giving them to an
LLM. With millions of chunks, the search is split across several servers (**nodes**), each holding some
**shards** (pieces of the data).

| Approach | How data is split | Speed | When nodes fail |
|---|---|---|---|
| **Hash sharding** (industry default) | Randomly | Slow: every query searches every shard | Every topic loses a little |
| **Semantic sharding** | By meaning (similar texts together) | Fast: a query searches only the few closest shards | **Some topics disappear completely** |
| **Our hybrid** | By meaning, plus a backup spread across all other nodes | Fast (same as semantic) | No topic disappears; loss is spread thinly |

**How the hybrid works.** Every shard has one full copy (its *primary*) on one node. Its backup copy is
cut into pieces, with one piece on every *other* node. Normal queries only use primaries, so they stay
fast. When a node dies, its shards are still answerable from the pieces on the surviving nodes. This
idea comes from classic databases (*interleaved declustering*); we apply it to semantic vector search.

**Research question:** can semantic sharding with spread-out backups match hash sharding's fault
tolerance, on average and per topic, while keeping semantic routing's lower search cost, at the same
storage cost?

---

## Status

| Week | Work | Status |
|---|---|---|
| 9 | Data, embeddings, ground truth, feasibility simulation | Done |
| 10 | Export layouts, shard node, Docker cluster | Done |
| 10 | Router (routing, failure detection, backup path) | Next |
| 11 | Hedging, self-healing, fault injection, load generator | Planned |
| 12 | Experiments, LLM accuracy runs, charts | Planned |
| 13 | Report, paper, presentation | Planned |

## Results so far (simulation)

An offline simulation on all 212k PubMedQA abstracts, comparing layouts at the **same storage (2×)**:

- **Semantic routing is much cheaper.** It finds ~96% of the true top-10 results while searching only
  14–22% of what hash sharding searches.
- **Semantic sharding is fragile per topic, not on average.** With half of 8 nodes down, the weakest
  topics keep only 53% of their results (hash: 73%), even though the average loss is similar.
- **The hybrid fixes most of that.** Same scenario: weak topics keep 62%, and the average loss is
  lower than both other layouts. Normal queries are as fast as semantic sharding.
- **Answers depend on retrieval.** The LLM scores 0.58 with no context, 0.72 with retrieved chunks and
  0.79 with the correct abstract, so failures will show up in answer quality.

Building the real indexes (FAISS HNSW) confirmed the simulation: recall dropped by only 0.1–0.6 points.

---

## How it works

```
PubMedQA ─► 1. build ─► vectors + answer key ─┬─► 2. simulate ─► results/sim/      (does the design work?)
                                              └─► 3. export ──► layouts on disk ─► 4. cluster of nodes
                                                                (manifest + indexes)    (Docker containers)
```

1. **Build** downloads PubMedQA, splits it into chunks, turns each chunk into a vector with an
   embedding model, and computes the exact best matches for every test question (the *answer key*).
2. **Simulate** tests the design offline: routing cost, which shards matter, what happens when nodes
   fail, and whether LLM answers depend on retrieval.
3. **Export** builds the real layouts for the three strategies: which node holds which shard, plus a
   search index file for every shard and backup piece. `manifest.json` describes everything.
4. **Cluster** starts one Docker container per node. Each container loads only its own shards and
   backup pieces and answers search requests over HTTP.

The **router** (next) will sit in front of the nodes: it picks the closest shards for each query,
detects dead nodes, and switches to backup pieces when needed.

---

## Setup

Requirements: [uv](https://docs.astral.sh/uv/), Python 3.13, Docker. Experiments run on an
MSI EdgeXpert (NVIDIA GB10, ARM64); everything also runs on a normal laptop for development.

```bash
uv sync          # install dependencies (on Linux, torch comes with CUDA support)
uv run pytest    # run the tests (~2 s)
```

Long jobs on the server: run them inside `tmux` so they survive a disconnect.

## Running it

### 1. Build the data
```bash
uv run python -m prep.build --config sim/config.yaml                    # full data (GPU recommended)
uv run python -m prep.build --config sim/config.yaml --subsample 2000   # small version for testing
```
Output goes to `data/full/` (or `data/sub2000/`).

### 2. Run the simulation
```bash
bash sim/run_all.sh          # build + Q1–Q4, prints summary tables
```
Q4 needs [Ollama](https://ollama.com) running with the model from `sim/config.yaml`
(`ollama pull llama3.1:8b`). Results and plots go to `results/sim/full/`.

### 3. Export the layouts
```bash
for L in hash semantic hybrid; do
  uv run python -m prep.export --config sim/config.yaml --layout experiments/layouts/$L.yaml --verify
done
```
Creates `data/full/configs/<layout>_N4/`. `--verify` searches the built indexes and reports recall.
Use `--nodes 8` for a different cluster size.

### 4. Start a cluster
```bash
uv run python experiments/cluster.py cores                              # show CPU core types
uv run python experiments/cluster.py up     data/full/configs/hybrid_N4  # start and check all nodes
uv run python experiments/cluster.py status data/full/configs/hybrid_N4
uv run python experiments/cluster.py kill   data/full/configs/hybrid_N4 1   # simulate a node failure
uv run python experiments/cluster.py revive data/full/configs/hybrid_N4 1
uv run python experiments/cluster.py down   data/full/configs/hybrid_N4
```
Nodes are reachable at `http://127.0.0.1:8100`, `8101`, … Each is pinned to its own fast CPU cores.

---

## Repository layout

```
prep/                 offline pipeline
  data.py               load PubMedQA, chunk, assign topics, make test/warm-up sets
  embed.py, truth.py    embeddings and the exact answer key
  sharding.py           split data into shards (k-means or hash)
  allocator.py          decide how many copies / backups each shard gets
  placement.py          put copies on nodes; spread backups into pieces
  indexes.py            FAISS HNSW search indexes
  build.py, export.py   command-line entry points
sim/                  feasibility simulation (Q1–Q4), config.yaml, run_all.sh
node/                 shard node service (FastAPI) + Dockerfile
experiments/
  layouts/              hash.yaml, semantic.yaml, hybrid.yaml
  cluster.py            start/stop/kill nodes with Docker Compose
tests/                unit tests (uv run pytest)
data/, results/       generated outputs (not in git)
```

Planned: `router/`, `controller/` (self-healing), `loadgen/`, `analysis/`, `paper/`.

---

## Glossary

| Term | Meaning |
|---|---|
| **Shard** | A piece of the data. We use **S = 32** shards. |
| **Node** | A server (here, a Docker container) holding some shards. We use **N = 4** (later 2–8). |
| **Fan-out m** | How many shards each query searches. Semantic routing uses **m = 7** of 32; hash searches all. |
| **Centroid** | The "average meaning" of a semantic shard; the router compares queries against these. |
| **Primary / backup pieces** | In the hybrid: one full copy of each shard, plus a backup split across the other nodes. |
| **Storage budget** | Total data stored, as a multiple of the corpus. All strategies get the same (2×). |
| **Recall@10** | Share of the true top-10 results the system returns. 0.96 = 9.6 of 10 found. |
| **Topic recall** | Recall averaged within one topic (e.g. "Breast Neoplasms"). The **10th-percentile topic** is our headline: how well the weak topics do. |
| **Load imbalance** | Busiest node's work ÷ average node's work. 1.00 is perfectly even. |
| **HNSW** | The fast approximate search index used inside each shard (via FAISS). |

## Data

[PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA): 212k biomedical abstracts (220k chunks).
The 1,000 expert-labelled yes/no/maybe questions are the test set; 5,000 other questions are used only to
measure which shards are popular. Embeddings: `BAAI/bge-small-en-v1.5`.
