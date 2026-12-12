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
| 10 | Router (routing, failure detection, backup path), first failure scenario | Done |
| 11 | 8-node scenario, hot-shard replicas, hedging, self-healing, skewed traffic | Done (code) |
| 11 | Network delay, scaling sweep (2–8 nodes), RAG accuracy from logs, confidence intervals, run-everything script | Done (code) |
| 12 | Experiments, LLM accuracy runs, charts | Next |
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
The first failure scenario on the real system (router + nodes, 2 of 4 nodes killed, small test data)
reproduced the simulation's numbers for all three layouts.

## Results on the real system

8 Docker nodes, full data, 2× storage, 4 nodes killed at once, every one of the 70 possible failures:

| Layout | Average loss | Weak topics (10th percentile) | Worst topic | Shards searched (healthy → failed) | Latency p50 / p99, healthy |
|---|---|---|---|---|---|
| Hash | 0.214 | **0.726** | **0.608** | 32 → 25 | 26 / 63 ms |
| Semantic | 0.196 | 0.526 | 0.224 | 7 → 7 | **15 / 31 ms** |
| Hybrid | **0.187** | 0.618 | 0.417 | 7 → 10.5 | 18 / 49 ms |

- **Semantic routing is faster:** 4.6× fewer shards per query and about 35–40% lower median latency.
- **The hybrid nearly doubles semantic's worst topic** (0.224 → 0.417) and closes about half of the gap
  to hash on weak topics, while losing the least on average. Hash still protects weak topics best.
- The real system matches the simulation to within 0.004 on every number above.
- Failed nodes are detected in about **1 second**.
- The cost: the hybrid's slowest queries are slower than semantic's when nothing has failed (p99 49 ms
  vs 31 ms, still below hash's 63 ms), because each shard has only one copy that answers queries. Extra
  copies of the busiest shards are the planned fix.
- Loss is measured against each layout's own healthy recall: hash starts at 0.999, the semantic layouts
  at 0.957. That is the price of searching 4.6× fewer shards.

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

1. **Build** downloads PubMedQA, splits it into chunks, turns each chunk into a vector with an
   embedding model, and computes the exact best matches for every test question (the *answer key*).
2. **Simulate** tests the design offline: routing cost, which shards matter, what happens when nodes
   fail, and whether LLM answers depend on retrieval.
3. **Export** builds the real layouts for the three strategies: which node holds which shard, plus a
   search index file for every shard and backup piece. `manifest.json` describes everything.
4. **Cluster** starts one Docker container per node. Each container loads only its own shards and
   backup pieces and answers search requests over HTTP.
5. **Router** sits in front of the nodes. For each query it picks the closest shards, sends one request
   per node, and merges the results. It checks every node's health twice a second; when a node dies,
   its shards are answered from the backup pieces on the other nodes (plus one extra nearby shard).
6. **Self-healing** (`controller/`): when a node stays dead for a few seconds, its data is rebuilt on
   the surviving nodes. The hybrid rebuilds each lost shard from its backup pieces on *all* survivors at
   once; the other layouts copy from the one surviving copy. All data moves over the network.
7. **Hedging** (optional): if a node is slower than usual, the router asks another copy as well and
   uses whichever answers first.
8. **Scenarios** run real traffic against the cluster while killing nodes, log every query, and a
   report turns the log into recall, topic recall, latency and cost numbers.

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
uv run python experiments/cluster.py delay  data/full/configs/hybrid_N4 --ms 5 --jitter-ms 1   # slow network
uv run python experiments/cluster.py clear  data/full/configs/hybrid_N4                        # normal network
uv run python experiments/cluster.py down   data/full/configs/hybrid_N4
```
Nodes are reachable at `http://127.0.0.1:8100`, `8101`, … Each is pinned to its own fast CPU cores.
`delay` uses Linux `tc netem` inside the containers to delay (and optionally drop, `--loss-pct 1`) the
packets the nodes send, on every node or only some (`--nodes 0`).

### 5. Run a failure scenario
```bash
uv run python experiments/run_scenario.py experiments/scenarios/kill2_N4.yaml
```
For each layout it starts the cluster, answers all 1,000 test questions, then kills every possible pair
of nodes in turn and answers them again. It prints a report and saves the full log under
`results/scenarios/`. The report also re-runs the simulation on exactly the same failures, so you can
see that the real system and the simulation agree.

| Scenario | Nodes | Killed at once | Failure sets | Notes |
|---|---|---|---|---|
| `kill2_N4.yaml` | 4 (2 cores each) | 2 | all 6 | first check against the simulation |
| `kill4_N8.yaml` | 8 (1 core each) | 4 | all 70 (~1 h) | half the cluster down; where the hybrid's gain is largest |
| `hot_N8.yaml` | 8 (1 core each) | 4 | 20 sampled | do extra copies of busy shards fix the hybrid's slow tail? (2× and 2.25× layouts) |
| `heal_N8.yaml` | 8 (1 core each) | 2, one after another | 3 sequences | does self-healing let the cluster survive a second failure? |
| `net_N8.yaml` | 8 (1 core each) | none | 5 network conditions | added delay, jitter, packet loss and one slow node: who suffers most? |
| `scale.yaml` | 2, 4, 6, 8 (1 core each) | half | all (~1.5 h) | does the hybrid's advantage grow with cluster size? |

`kill4_N8` needs the 8-node layouts: run step 3 again with `--nodes 8`.

Useful options:
- `--sample-sets 10` tries only 10 random failure sets: much faster, still checked against the
  simulation on those same sets, but not an average over every possible failure.
- `--subsample 2000 --backend process` runs on a laptop without Docker, using plain local processes
  and the small data.

- `--layouts semantic,hybrid` runs only some layouts (e.g. to redo part of a run).
- `--runtime hedge=true` or `--runtime self_healing=false` switches a router feature for one run, for
  comparisons with and without it (the change is recorded in the log).

`hot_N8` also needs the 2.25× layouts: run step 3 with `--nodes 8` for `semantic_225` and `hybrid_hot_225`.
Run `heal_N8` twice, with and without `--runtime self_healing=false`, to see what healing buys.
`scale` needs every layout exported at 2, 4, 6 and 8 nodes (the export loop is at the top of the scenario
file); `--nodes 2,4` runs only some sizes. Run `net_N8` with and without `--runtime hedge=true`. With
`--backend process` the network is emulated inside the router (delay and jitter only roughly match netem).

Re-print a report any time with `uv run python analysis/scenario_report.py <run.jsonl>`. Give it several
`run.jsonl` files of the same scenario to report them together (each layout may appear in only one).

Reports end with **95% confidence intervals**: the 1,000 test questions are resampled (within each topic)
1,000 times and every metric is recomputed. Differences between layouts get paired intervals (both layouts
answer the same questions), e.g. "hybrid − semantic, 10th-percentile topic recall: +0.09 [+0.07, +0.11]".

### 6. RAG answer accuracy
```bash
uv run python analysis/rag_accuracy.py results/scenarios/scale/full/<timestamp>/run.jsonl --nodes 8
```
Asks the LLM (Ollama, settings in `sim/config.yaml`) each question with the top-5 chunks the system
actually retrieved, healthy and in every failure set, plus two references: no context and the right
abstract. Reports accuracy, its drop under failure and per-topic accuracy (with confidence intervals), and
whether topics that lose recall also lose accuracy. Answers are cached, and identical contexts are asked
only once. `--dry-run` counts the LLM calls first; `--sets 20` or `--questions 500` makes it smaller.

Layouts with the same storage lose about the same amount of data on average, so their mean accuracy under
failure is nearly equal by construction. The report therefore also gives the spread over failure sets: the
worst set's accuracy, the standard deviation across sets, the share of sets with a large drop, and the share
of queries that lose (almost) all their results. A run with several kill counts (`kills_N8`) is reported per
number of dead nodes.

The LLM is the slow part (about 1.4 prompts/s on the GB10 with one request at a time, 1.9/s with 8 parallel
slots). A progress line is printed every 15 s; every answer is saved at once, so a stopped run continues where
it was; failed requests are retried with fewer workers, and the run pauses if memory runs short.

The default temperature is 0 (the model always gives its most likely answer). To see whether the results
hold when the model samples, ask again at other temperatures:
```bash
RAG_TEMPS="0.3 0.7 1" RAG_SEEDS="0" bash experiments/run_all.sh rag_temps 2>&1 | tee results/rag_temps_console.log
uv run --with reportlab python analysis/temperature_report.py --out reports/results_temperature.pdf
```
`rag_temps` repeats the RAG step on the newest `kills_N8` and `scale` runs for every temperature and LLM seed
(`--temperature`, `--llm-seed` of `rag_accuracy.py`). Nothing is cached for a new temperature and seed, so
each one asks every prompt again: about 3 h for the kills run and 5 h for the scale run. Results are written
next to each run as `rag_summary_t<temp>_s<seed>.json`; the temperature-0 files are not touched.
`RAG_TEMP_RUNS=kills` does the kills run only. `temperature_report.py` puts every temperature side by side
(worst-set and mean accuracy, paired differences, spread over failure sets), averaging over seeds.

### 6b. Realistic failures and failures during healing
```bash
uv run python experiments/run_scenario.py experiments/scenarios/kills_N8.yaml    # 1, 2, 3 of 8 dead, every set
uv run python experiments/run_scenario.py experiments/scenarios/heal2_N8.yaml    # 2nd failure 10 s after the 1st
```
`kills_N8` kills 1, 2 and 3 of 8 nodes in every combination (92 sets per layout, healing off) and reports the
mean and the worst set per number of dead nodes. `heal2_N8` kills every pair of nodes 10 s apart with healing
on, so the second failure lands while the first is still being repaired (`--failures gap_s=6` for other gaps).

### 7. Run everything
```bash
tmux new -s runs
bash experiments/run_all.sh 2>&1 | tee results/run_all_console.log
```
Exports whatever is missing, then runs `heal_N8`, `hot_N8`, `net_N8` (each with and without its feature),
`scale`, `kills_N8`, `heal2_N8`, and RAG accuracy on the scale and kills runs. Output is shown as it happens
(one line per failure set or every 15 s of LLM work, with the time left) and written to
`results/run_all/<timestamp>/`. `bash experiments/run_all.sh kills heal2 rag_kills` runs only some steps.
The RAG steps start a private Ollama with 8 parallel slots (settings at the top of the script) and stop it
afterwards; they take hours, depending on how many prompts are new.

To run the router as a standalone service instead:
```bash
LAYOUT_DIR=data/full/configs/hybrid_N4 ENDPOINTS=experiments/generated/hybrid_N4.endpoints.json   uv run uvicorn --factory router.app:from_env --port 8000
```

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
router/               query router: core.py (routing, health checks, backup path, hedging), app.py (service)
controller/           healer.py: self-healing (rebuild a dead node's data on the survivors)
experiments/
  layouts/              hash.yaml, semantic.yaml, hybrid.yaml
  scenarios/            scenarios (kill2_N4, kill4_N8, hot_N8, heal_N8, net_N8, scale)
  cluster.py            start/stop/kill nodes with Docker Compose; network delay with tc netem
  run_scenario.py       run a scenario: traffic + node kills, one log line per query
  run_all.sh            every remaining experiment in one go
analysis/
  scenario_report.py    metrics from a scenario log (+ confidence intervals)
  stats.py              bootstrap confidence intervals
  rag_accuracy.py       LLM answer accuracy from a scenario log
tests/                unit tests (uv run pytest)
data/, results/       generated outputs (not in git)
```

Planned: `paper/`.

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
| **Hot replica** | An extra full copy of a busy shard, so its traffic can be split between two nodes. |
| **Hedging** | Asking a second copy when the first is slow, and keeping the faster answer. |
| **Self-healing** | Rebuilding a dead node's data on the surviving nodes, so the next failure finds a full set of copies. |

## Data

[PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA): 212k biomedical abstracts (220k chunks).
The 1,000 expert-labelled yes/no/maybe questions are the test set; 5,000 other questions are used only to
measure which shards are popular. Embeddings: `BAAI/bge-small-en-v1.5`.
