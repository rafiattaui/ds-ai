#!/usr/bin/env bash
# Every real-system experiment in one go, on the GB10. Run it inside tmux so it survives a disconnect:
#   tmux new -s runs
#   bash experiments/run_all.sh 2>&1 | tee results/run_all_console.log
#   bash experiments/run_all.sh kills heal2 rag_kills     # only these steps, in this order
#
# Steps (default order: cluster runs first, the long LLM steps last)                        rough time
#   exports    every layout x node count the scenarios need (existing exports are kept)     10-30 min
#   heal       heal_N8 with self-healing, then without                                      ~15 min
#   hot        hot_N8 without hedging, then with                                            ~20 min
#   net        net_N8 without hedging, then with                                            ~5 min
#   scale      scale: 2, 4, 6, 8 nodes, half killed (its 8-node part repeats kill4_N8)       ~40 min
#   kills      kills_N8: 1, 2 and 3 of 8 nodes dead, every set, all five layouts            ~50 min
#   heal2      heal2_N8: a second failure 10 s after the first, every pair of nodes         ~40 min
#   rag        RAG accuracy on the scale run's 8-node part (cached after the first run)     minutes if cached
#   rag_kills  RAG accuracy on the kills run, per number of dead nodes                      hours (see below)
#   kill4      kill4_N8 again (optional, not in the default list: scale already covers it)
#   rag_temps  RAG accuracy again at other LLM temperatures (optional, not in the default list)  ~9 h per
#              temperature and seed for both runs; ~3 h for the kills run alone
#
# Progress: every step's output is shown here as it happens AND written to results/run_all/<timestamp>/
# <name>.log (the log keeps everything; the screen leaves out container start-up noise). Scenario steps print
# one line per pass / failure set with the count done and the time left; the rag steps print one line every
# 15 s (prompts done, rate, time left, workers, free memory).
# A failing step is reported and the script carries on with the next one; a summary comes at the end.
#
# The rag steps ask the LLM tens of thousands of prompts; the GPU, not this script, sets the pace (measured on
# the GB10 with llama3.1:8b: 1.4 prompts/s on the system Ollama, which serves one request at a time; 1.75/s
# with 4 parallel slots, 1.9/s with 8). So by default they start a private Ollama on another port with
# RAG_PARALLEL slots, reading the system's model store, and stop it afterwards. Answers are cached one by one
# (results/rag/<data>/cache.jsonl), so an interrupted rag step continues where it stopped.
#   RAG_OLLAMA=system      use the Ollama of sim/config.yaml instead (no second server)
#   RAG_PARALLEL=8         slots and concurrent requests of the private server
#   RAG_PORT=11435         its port
#   RAG_MIN_FREE_GB=30     start it only with this much free memory (it needs up to ~22 GB), else use the system's
#   RAG_LAYOUTS=hash,semantic,hybrid   ask for these layouts only (default: all in the run)
# rag_accuracy itself halves its workers when a request fails or times out and pauses when memory runs short.
#
# rag_temps repeats the rag steps above temperature 0 (the default steps run at the config's temperature, 0).
# Nothing is cached for a new temperature and seed, so every prompt is asked again. Each temperature and seed
# does the kills run (1-3 dead) and then the scale run (4 dead), so results are complete one seed at a time. Results are written next to each run
# as rag_summary_t<temp>_s<seed>.json; analysis/temperature_report.py puts them side by side.
#   RAG_TEMPS="0.3 0.7 1"       temperatures
#   RAG_SEEDS="0"               LLM seeds per temperature, e.g. "0 1 2" for three samples
#   RAG_TEMP_RUNS="kills scale" which runs: kills (1-3 of 8 dead) and/or scale (4 of 8 dead)
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1 TOKENIZERS_PARALLELISM=false

CFG=sim/config.yaml
STEPS=("$@")
[[ ${#STEPS[@]} -eq 0 ]] && STEPS=(exports heal hot net scale kills heal2 rag rag_kills)
OUT="results/run_all/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
FAILED=()
RAG_OLLAMA=${RAG_OLLAMA:-private}
RAG_PARALLEL=${RAG_PARALLEL:-8}
RAG_PORT=${RAG_PORT:-11435}
RAG_MIN_FREE_GB=${RAG_MIN_FREE_GB:-30}
RAG_TEMPS=${RAG_TEMPS:-0.3 0.7 1}
RAG_SEEDS=${RAG_SEEDS:-0}
RAG_TEMP_RUNS=${RAG_TEMP_RUNS:-kills scale}
LLM_PID=""
# start-up noise kept in the logs but not shown on screen
QUIET='^(Uninstalled|Installed|Resolved|Audited|Prepared) [0-9]+ package|^ *node[0-9]+: .* OK$|^(compose|endpoints): |^ *(Container|Network|Volume) |^stopped$|^started [0-9]+ nodes'

say() { echo "[$(date +%H:%M:%S)] $*"; }
DIRTY=$([[ -n $(git status --porcelain --untracked-files=no 2>/dev/null) ]] && echo " + uncommitted changes")
say "== run_all: ${STEPS[*]} | commit $(git rev-parse --short HEAD 2>/dev/null)$DIRTY | logs: $OUT"

cleanup() {  # node containers left by a crashed step would block the next cluster's ports
  local ids
  ids=$(docker ps -aq --filter "name=dsai-node" 2>/dev/null)
  if [[ -n "$ids" ]]; then docker rm -f $ids > /dev/null; fi
}

run() {  # run <name> <command...>: output to the screen and to the log as it happens; failures recorded
  local name=$1 t0=$SECONDS rc
  shift
  say "-- $name: $*"
  "$@" 2>&1 | tee "$OUT/$name.log" | grep --line-buffered -v -E "$QUIET" | sed -u 's/^/   /'
  rc=${PIPESTATUS[0]}
  if [[ $rc -eq 0 ]]; then
    say "-- $name done in $(( (SECONDS - t0) / 60 )) min"
  else
    say "-- $name FAILED (exit $rc) after $(( (SECONDS - t0) / 60 )) min; full output: $OUT/$name.log"
    FAILED+=("$name")
  fi
  cleanup
}

scenario() {  # scenario <name> <scenario file> [run_scenario options]
  local name=$1 file=$2
  shift 2
  run "$name" uv run python experiments/run_scenario.py "$file" --config "$CFG" "$@"
}

export_layout() {  # export_layout <layout> <nodes>
  if [[ -f "data/full/configs/$1_N$2/manifest.json" ]]; then
    echo "   $1_N$2 already exported"
  else
    run "export_$1_N$2" uv run python -m prep.export --config "$CFG" --layout "experiments/layouts/$1.yaml" \
      --nodes "$2" --verify
  fi
}

# ------------------------------------------------------------------------------------------------ LLM server

cfg_llm() { uv run python -c "import yaml; print(yaml.safe_load(open('$CFG'))['llm']['$1'])" 2>/dev/null; }
free_gb() { awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo; }
has_model() { curl -s -m 5 "$1/api/tags" | grep -q "\"$2\""; }

llm_down() {
  if [[ -n "$LLM_PID" ]]; then
    kill "$LLM_PID" 2>/dev/null
    wait "$LLM_PID" 2>/dev/null
    say "   private Ollama stopped"
    LLM_PID=""
  fi
}
trap llm_down EXIT

llm_up() {  # sets LLM_URL and LLM_PARALLEL; returns 1 if no server has the model
  local model sys_url models url i
  model=$(cfg_llm model)
  sys_url=$(cfg_llm url)
  LLM_URL=$sys_url
  LLM_PARALLEL=$(cfg_llm parallel)
  if [[ "$RAG_OLLAMA" == private ]] && command -v ollama > /dev/null; then
    models=${OLLAMA_MODELS:-/usr/share/ollama/.ollama/models}
    [[ -r "$models/manifests" ]] || models="$HOME/.ollama/models"
    url="http://127.0.0.1:$RAG_PORT"
    if has_model "$url" "$model"; then
      say "   an Ollama already listens on port $RAG_PORT: using it with $RAG_PARALLEL requests at a time"
      LLM_URL=$url LLM_PARALLEL=$RAG_PARALLEL
    elif [[ ! -r "$models/manifests" ]]; then
      say "   no readable Ollama model store: using the system Ollama (one request at a time, slower)"
    elif (( $(free_gb) < RAG_MIN_FREE_GB )); then
      say "   only $(free_gb) GB of memory free (< RAG_MIN_FREE_GB=$RAG_MIN_FREE_GB): using the system Ollama"
    else
      OLLAMA_HOST="127.0.0.1:$RAG_PORT" OLLAMA_MODELS="$models" OLLAMA_NUM_PARALLEL="$RAG_PARALLEL" \
        OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=30m ollama serve > "$OUT/ollama_private.log" 2>&1 &
      LLM_PID=$!
      for i in $(seq 30); do has_model "$url" "$model" && break; sleep 1; done
      if has_model "$url" "$model"; then
        say "   private Ollama on port $RAG_PORT with $RAG_PARALLEL slots (log: $OUT/ollama_private.log)"
        LLM_URL=$url LLM_PARALLEL=$RAG_PARALLEL
      else
        say "   the private Ollama did not come up (see $OUT/ollama_private.log): using the system Ollama"
        llm_down
      fi
    fi
  fi
  if ! has_model "$LLM_URL" "$model"; then
    say "   model $model not available at $LLM_URL (start 'ollama serve', then 'ollama pull $model')"
    return 1
  fi
}

rag_on() {  # rag_on <step name> <scenario name> [rag_accuracy options]: RAG accuracy on that scenario's latest run
  local name=$1 scn=$2 run_file
  shift 2
  run_file=$(ls -t results/scenarios/"$scn"/full/*/run.jsonl 2>/dev/null | head -1)
  if [[ -z "$run_file" ]]; then
    say "-- $name skipped: no $scn run on the full data yet (run its scenario step first)"
    FAILED+=("$name")
    return
  fi
  if ! llm_up; then
    FAILED+=("$name")
    return
  fi
  run "$name" uv run python analysis/rag_accuracy.py "$run_file" "$@" --config "$CFG" --llm-url "$LLM_URL" \
    --parallel "$LLM_PARALLEL" ${RAG_LAYOUTS:+--layouts "$RAG_LAYOUTS"}
  llm_down
}

# ------------------------------------------------------------------------------------------------ steps

step_exports() {
  for L in hash semantic hybrid semantic_225 hybrid_hot_225; do export_layout "$L" 8; done
  for N in 2 4 6; do for L in hash semantic hybrid; do export_layout "$L" "$N"; done; done
}
step_heal() {
  scenario heal_on experiments/scenarios/heal_N8.yaml
  scenario heal_off experiments/scenarios/heal_N8.yaml --runtime self_healing=false
}
step_hot() {
  scenario hot experiments/scenarios/hot_N8.yaml
  scenario hot_hedge experiments/scenarios/hot_N8.yaml --runtime hedge=true
}
step_net() {
  scenario net experiments/scenarios/net_N8.yaml
  scenario net_hedge experiments/scenarios/net_N8.yaml --runtime hedge=true
}
step_scale() { scenario scale experiments/scenarios/scale.yaml; }
step_kill4() { scenario kill4 experiments/scenarios/kill4_N8.yaml; }
step_kills() { scenario kills experiments/scenarios/kills_N8.yaml; }
step_heal2() { scenario heal2 experiments/scenarios/heal2_N8.yaml; }
step_rag() { rag_on rag scale --nodes 8; }
step_rag_kills() { rag_on rag_kills kills_N8; }
step_rag_temps() {
  local r t s
  for t in $RAG_TEMPS; do for s in $RAG_SEEDS; do for r in $RAG_TEMP_RUNS; do
    case $r in
      kills) rag_on "rag_kills_t${t}_s${s}" kills_N8 --temperature "$t" --llm-seed "$s" ;;
      scale) rag_on "rag_scale_t${t}_s${s}" scale --nodes 8 --temperature "$t" --llm-seed "$s" ;;
      *) say "-- rag_temps: unknown run '$r' in RAG_TEMP_RUNS (kills, scale)"; FAILED+=("rag_temps_$r") ;;
    esac
  done; done; done
}

for s in "${STEPS[@]}"; do
  if declare -F "step_$s" > /dev/null; then
    say "== $s"
    "step_$s"
  else
    say "== unknown step '$s' (steps: exports heal hot net scale kills heal2 rag rag_kills rag_temps kill4)"
    FAILED+=("$s")
  fi
done

say "== finished in $(( SECONDS / 60 )) min; logs: $OUT"
if [[ ${#FAILED[@]} -gt 0 ]]; then
  say "== FAILED: ${FAILED[*]}"
  exit 1
fi
say "== all steps succeeded"
