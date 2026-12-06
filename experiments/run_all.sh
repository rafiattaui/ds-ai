#!/usr/bin/env bash
# Every remaining real-system experiment in one go, on the GB10. Run it inside tmux so it survives a
# disconnect:
#   tmux new -s runs
#   bash experiments/run_all.sh 2>&1 | tee results/run_all_console.log
#   bash experiments/run_all.sh heal net           # only these steps, in this order
#
# Steps (default order: short ones first, so results arrive early)                      rough time
#   exports  every layout x node count the scenarios need (existing exports are kept)     10-30 min
#   heal     heal_N8 with self-healing, then without                                     ~20 min
#   hot      hot_N8 without hedging, then with                                           ~1 h
#   net      net_N8 without hedging, then with                                           ~30 min
#   scale    scale: 2, 4, 6, 8 nodes, half killed (its 8-node part repeats kill4_N8)      ~1.5 h
#   rag      RAG accuracy (H5) on the scale run's 8-node part; needs Ollama + the model   1-2 h
#   kill4    kill4_N8 again (optional, not in the default list: scale already covers it)
#
# Each step's full output goes to results/run_all/<timestamp>/<name>.log; the reports are printed here.
# A failing step is reported and the script carries on with the next one; a summary comes at the end.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1 TOKENIZERS_PARALLELISM=false

CFG=sim/config.yaml
STEPS=("$@")
[[ ${#STEPS[@]} -eq 0 ]] && STEPS=(exports heal hot net scale rag)
OUT="results/run_all/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
FAILED=()
DIRTY=$([[ -n $(git status --porcelain --untracked-files=no 2>/dev/null) ]] && echo " + uncommitted changes")
echo "== run_all: ${STEPS[*]} | commit $(git rev-parse --short HEAD 2>/dev/null)$DIRTY | logs: $OUT"

cleanup() {  # node containers left by a crashed step would block the next cluster's ports
  local ids
  ids=$(docker ps -aq --filter "name=dsai-node" 2>/dev/null)
  if [[ -n "$ids" ]]; then docker rm -f $ids > /dev/null; fi
}

run() {  # run <name> <command...>: full output to the log, the report part on screen, failures recorded
  local name=$1 t0=$SECONDS
  shift
  echo "-- $name: $*"
  if "$@" > "$OUT/$name.log" 2>&1; then
    if grep -q -e '^-> ' -e '^RAG accuracy' "$OUT/$name.log"; then
      sed -n '/^\(-> \|RAG accuracy\)/,$p' "$OUT/$name.log"
    else
      tail -3 "$OUT/$name.log"
    fi
    echo "-- $name done in $(( (SECONDS - t0) / 60 )) min"
  else
    echo "-- $name FAILED after $(( (SECONDS - t0) / 60 )) min; end of $OUT/$name.log:"
    tail -15 "$OUT/$name.log"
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
step_rag() {
  local url model run_file
  url=$(uv run python -c "import yaml; print(yaml.safe_load(open('$CFG'))['llm']['url'])")
  model=$(uv run python -c "import yaml; print(yaml.safe_load(open('$CFG'))['llm']['model'])")
  if ! curl -s -m 3 "$url/api/tags" | grep -q "\"$model\""; then
    echo "-- rag skipped: model $model not available at $url (start 'ollama serve', then 'ollama pull $model')"
    FAILED+=(rag)
    return
  fi
  run_file=$(ls -t results/scenarios/scale/full/*/run.jsonl 2>/dev/null | head -1)
  if [[ -z "$run_file" ]]; then
    echo "-- rag skipped: no scale run on the full data yet (run the scale step first)"
    FAILED+=(rag)
    return
  fi
  run rag uv run python analysis/rag_accuracy.py "$run_file" --nodes 8 --config "$CFG"
}

for s in "${STEPS[@]}"; do
  if declare -F "step_$s" > /dev/null; then
    echo "== $s"
    "step_$s"
  else
    echo "== unknown step '$s' (steps: exports heal hot net scale rag kill4)"
    FAILED+=("$s")
  fi
done

echo "== finished in $(( SECONDS / 60 )) min; logs: $OUT"
if [[ ${#FAILED[@]} -gt 0 ]]; then
  echo "== FAILED: ${FAILED[*]}"
  exit 1
fi
echo "== all steps succeeded"
