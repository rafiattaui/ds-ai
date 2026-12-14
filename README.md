# Topic-Resilient Semantic Sharding for Distributed RAG

A distributed vector-search system for retrieval-augmented generation (RAG) that keeps the speed of
**semantic sharding** while avoiding its main weakness: losing whole topics when servers fail.

**Research question:** at the same storage cost, can semantic sharding with spread-out backups match hash
sharding's fault tolerance, on average *and per topic*, while keeping semantic routing's lower search cost?

**Short answer:** mostly yes. The hybrid searches 4.6× fewer shards than hash, loses the least recall on
average, and gives the best *worst-case* answer accuracy under failure. Hash still protects the weakest
topics' recall best, and the hybrid pays for its resilience with a slower tail when nothing has failed.

---

## The idea

A RAG system finds the most relevant text chunks for a question and hands them to an LLM. At scale, the
vector index is split into **shards** spread over several **nodes**.

| Layout | How data is split | Search cost | When nodes fail |
|---|---|---|---|
| **Hash** (industry default) | Randomly; 2 full copies on mirrored node pairs | Every query searches all 32 shards | Every topic loses a little |
| **Semantic** | By meaning (k-means); 2 full copies on mirrored node pairs | A query searches the 7 closest shards | **Some topics disappear** |
| **Hybrid** (ours) | By meaning; 1 full copy + a backup cut into pieces on *every other* node | Same as semantic when healthy | Loss is spread thinly over all topics |

In the hybrid, normal queries use only the primaries. When a node dies, its shards are answered from the
backup pieces on all survivors (plus one extra nearby shard). The idea is *interleaved declustering* from
classic databases, applied to semantic vector search. All layouts use the same **2× storage**.

## Key results

Real system: router + 8 Docker nodes, full PubMedQA corpus (~220k chunks), 1,000 expert-labelled test
questions, 32 shards. Every possible set of dead nodes is tested (e.g. all 70 ways to kill 4 of 8).
Full tables: `reports/results_final.pdf` (generated, not in git).

**Retrieval with 4 of 8 nodes dead**

| Layout | Mean recall loss | Weak topics (p10 recall) | Worst topic | Shards searched (healthy → failed) | Latency p50 / p99, healthy |
|---|---|---|---|---|---|
| Hash | 0.214 | **0.726** | **0.608** | 32 → 25 | 25 / 68 ms |
| Semantic | 0.196 | 0.526 | 0.224 | 7 → 7 | **15 / 32 ms** |
| Hybrid | **0.187** | 0.618 | 0.417 | 7 → 10.5 | 17 / 53 ms |

**LLM answer accuracy under failure** (llama3.1:8b, top-5 retrieved chunks, temperature 0)

| Dead nodes | Hash worst set | Semantic worst set | Hybrid worst set | Hybrid − semantic (paired 95% CI) |
|---|---|---|---|---|
| 2 | 0.670 | 0.663 | **0.724** | +0.061 [+0.045, +0.077] |
| 3 | 0.670 | 0.663 | **0.699** | +0.036 [+0.020, +0.052] |
| 4 | 0.612 | 0.580 | **0.666** | +0.086 [+0.063, +0.109] |

What this shows:

- **Semantic routing is much cheaper:** 4.6× fewer shards per query and ~40% lower median latency than
  hash, at a healthy recall of 0.957 (vs 0.999 for hash).
- **Semantic sharding is fragile per topic, not on average.** Mean losses are similar across layouts, but
  with 4 dead semantic's worst topic keeps only 22% of its results and 14% of queries "black out" (recall ≤ 0.2).
- **The hybrid fixes most of that:** it nearly doubles semantic's worst topic (0.224 → 0.417), cuts
  blackouts to 0.6% (same as hash), and has the lowest mean loss.
- **Its advantage is consistency.** Mean accuracy is nearly identical across layouts (equal storage loses
  equal data on average), but the hybrid's *worst* failure is clearly better than both others. With 3 dead,
  0% of hybrid failure sets drop accuracy by more than 5 points, against 43% for hash and 32% for semantic.
  This holds at temperatures 0, 0.3, 0.7 and 1 (3 seeds each).
- **Answers follow retrieval:** accuracy is 0.76 when the correct abstract is retrieved vs 0.48 without
  (no context: 0.57). Per-topic recall drops correlate with accuracy drops (r ≈ 0.44 at temperature 0).
- **Self-healing:** after a node dies its data is rebuilt on the survivors. The hybrid restores service
  fastest (4.0 s vs 5.3–6.5 s) because it rebuilds from ~6 nodes in parallel, but moves ~3× more data.
  Without healing, killing a mirrored pair costs hash/semantic 0.25–0.27 recall; the hybrid only 0.014.
- **The real system matches the offline simulation** to within ~0.004 on recall metrics, at every cluster
  size from 2 to 8 nodes. Failed nodes are detected in about 1 s.
- **Costs and limits:** the hybrid's healthy p99 is higher than semantic's (one serving copy per shard, so
  no load spreading or hedging). Hedging helped little under emulated network delay/loss for any layout.

---

## How it works

```
PubMedQA ─► 1. build ─► vectors + answer key ─┬─► 2. simulate ─► results/sim/      (does the design work?)
                                              └─► 3. export ──► layouts on disk ─► 4. cluster of nodes
                                                                (manifest + indexes)    (Docker containers)
                                                                                           ▲
                                                 6. scenario ─► 5. router ─────────────────┘
                                                 (traffic + node kills, logs every query)
```

1. **Build:** chunk PubMedQA, embed with `BAAI/bge-small-en-v1.5`, compute exact top-10 neighbours for every
   test question (the answer key).
2. **Simulate:** offline feasibility checks (routing cost, shard popularity, failure impact, LLM sensitivity).
3. **Export:** produce each layout's shard placement plus a FAISS HNSW index per shard and backup piece,
   described by `manifest.json`.
4. **Nodes** (FastAPI, one Docker container each, pinned to its own cores) load only their own shards.
5. **Router:** routes each query to the m = 7 nearest shard centroids, sends one request per node, merges
   results. Health checks every 0.5 s; on failure it switches to backup pieces. Optional hedging and hot-shard
   replicas.
6. **Controller:** self-healing rebuilds a dead node's data on the survivors over the network.
7. **Scenarios** run real traffic while killing nodes (or adding delay/loss with `tc netem`) and log every
   query. Analysis turns logs into recall, per-topic recall, latency, cost and LLM accuracy, with **bootstrap
   95% confidence intervals** (questions resampled within topic; paired differences between layouts).

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/), Python 3.13, Docker; [Ollama](https://ollama.com) for the
LLM steps. Experiments ran on an NVIDIA GB10 (ARM64); everything also runs on a laptop with small data.

```bash
uv sync && uv run pytest                                                 # install, run tests (~2 s)
uv run python -m prep.build --config sim/config.yaml --subsample 2000    # small data set
uv run python experiments/run_scenario.py experiments/scenarios/kill2_N4.yaml \
    --subsample 2000 --backend process                                   # failure scenario, no Docker
bash experiments/run_all.sh                                              # every experiment (hours, full data)
```

The full command reference (building, exporting layouts, managing the cluster, every scenario, RAG accuracy,
temperature runs) is in [docs/RUNNING.md](docs/RUNNING.md).

## Repository layout

```
prep/          offline pipeline: data, embeddings, answer key, sharding, allocation, placement, FAISS indexes
sim/           offline feasibility simulation (Q1–Q4) and config.yaml
node/          shard node service (FastAPI) + Dockerfile
router/        query router: routing, health checks, backup path, hedging
controller/    self-healing
experiments/   layouts, scenarios, cluster control (Docker Compose, tc netem), scenario runner, run_all.sh
analysis/      scenario reports, bootstrap CIs, RAG accuracy, temperature comparison
tests/         unit tests
docs/          detailed run instructions
data/, results/, reports/   generated outputs (not in git)
```

## Glossary

| Term | Meaning |
|---|---|
| **Shard / node** | A piece of the data (S = 32) / a server holding some shards (N = 2–8 Docker containers). |
| **Fan-out m** | Shards searched per query: 7 of 32 for semantic routing, all 32 for hash. |
| **Primary / backup pieces** | Hybrid: one full copy of each shard, plus a backup split across all other nodes. |
| **Recall@10** | Share of the true top-10 results returned. Loss is measured against each layout's own healthy recall. |
| **Topic recall (p10)** | Recall averaged within a topic (e.g. "Breast Neoplasms"); p10 = the bottom-10% topics. |
| **Worst set** | The set of dead nodes that hurts a layout most. |
| **Hedging** | Also asking a second copy when the first is slow, keeping the faster answer. |
| **Self-healing** | Rebuilding a dead node's data on the survivors before the next failure. |

## Data

[PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA): 212k biomedical abstracts (220k chunks). The
1,000 expert-labelled yes/no/maybe questions are the test set; 5,000 others are used only to estimate shard
popularity.

## Status

Implementation and all experiments are done (6–10 December 2026). Remaining: report, paper and presentation.
