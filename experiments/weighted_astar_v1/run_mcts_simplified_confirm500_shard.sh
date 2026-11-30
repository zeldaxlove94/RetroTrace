#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:-0}"
SHARD="${SHARD:-0}"
NUM_SHARDS=2
SYNTH_ROOT="${SYNTH_ROOT:-/home/lyq/deepseek/syntheseus-v0.8.0}"
BASE="work/weighted_astar_paroutes_n5/simplified_confirm500_v1"
OUT="$BASE/mcts_first_solution_v1/shard_${SHARD}_of_${NUM_SHARDS}"
RUNNER="experiments/weighted_astar_v1/run_syntheseus_mcts_pilot.py"

if [[ "$SHARD" -lt 0 || "$SHARD" -ge "$NUM_SHARDS" ]]; then
  echo "SHARD must be 0 or 1" >&2
  exit 2
fi

export PYTHONPATH="$SYNTH_ROOT:${PYTHONPATH:-}"
mkdir -p "$OUT/raw_runner" "$OUT/cache"

CUDA_VISIBLE_DEVICES="$GPU" python -u "$RUNNER" \
  --targets "$BASE/targets.jsonl" \
  --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
  --manifest work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json \
  --cache-dir "$OUT/cache" \
  --output-dir "$OUT/raw_runner" \
  --device cuda:0 \
  --max-targets 250 \
  --shard-index "$SHARD" \
  --num-shards "$NUM_SHARDS" \
  --model-call-limit 100 \
  --time-limit-seconds 300 \
  --branch-mode dual \
  --probability-mode branch_balanced \
  --ranking-mode generator_score \
  --policy-temperature 3.0 \
  --value-constant 0.5 \
  --bound-constant 100 \
  --stop-on-first-solution \
  --claim-policy PAROUTES_FIXED_CONFIRMATORY500_MCTS_BASELINE \
  --seed 42 \
  2>&1 | tee -a "$OUT/run.log"

echo "MCTS Confirmatory-500 shard complete: $OUT/raw_runner/summary.json"
