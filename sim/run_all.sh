#!/usr/bin/env bash
# Full feasibility run on the GB10. Usage:
#   bash sim/run_all.sh              # full corpus
#   bash sim/run_all.sh 20000        # dev subsample
# Prints only the summary tables; full logs land in results/sim/<run>/*.log. Paste the summary back.
set -euo pipefail
cd "$(dirname "$0")/.."

SUB=${1:-}
ARGS=(--config sim/config.yaml)
RUN=full
if [[ -n "$SUB" ]]; then ARGS+=(--subsample "$SUB"); RUN="sub$SUB"; fi
OUT="results/sim/$RUN"
mkdir -p "$OUT"
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1 TOKENIZERS_PARALLELISM=false

echo "== env"
uv run python -c "import torch, platform; print(platform.machine(), torch.__version__, 'cuda', torch.cuda.is_available())"

step() {  # step <name> <module> [extra args]; keep last N summary lines on screen
  local name=$1 mod=$2; shift 2
  echo "== $name"
  uv run python -m "$mod" "${ARGS[@]}" "$@" > "$OUT/$name.log" 2>&1 || { echo "FAILED, see $OUT/$name.log"; tail -20 "$OUT/$name.log"; exit 1; }
}

step build prep.build
grep -E "^\{" "$OUT/build.log" || true

step q1 sim.q1_routing
grep -A20 "^ *S *kind" "$OUT/q1.log"

step q2 sim.q2_value
grep -B1 -A40 "^S=" "$OUT/q2.log" | grep -v "Model-predicted" | sed '/^ zipf   N/,$d'

step q3 sim.q3_failures
sed -n '/Mean recall LOSS/,$p' "$OUT/q3.log"

if curl -s -m 3 "$(uv run python -c "import yaml;print(yaml.safe_load(open('sim/config.yaml'))['llm']['url'])")/api/tags" > /dev/null; then
  step q4 sim.q4_llm
  sed -n '/^Labels/,$p' "$OUT/q4.log"
else
  echo "== q4 skipped: Ollama not reachable (start it with 'ollama serve' and pull the model in sim/config.yaml)"
fi
echo "== done -> $OUT (plots: *.png)"
