#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:-0}"
SHARD="${SHARD:-0}"
NUM_SHARDS="${NUM_SHARDS:-2}"
STAGE="${STAGE:-2}"
BASE="work/weighted_astar_paroutes_n5/simplified_confirm500_v1"
CASCADE="$BASE/simplified_cascade_v1"
MANIFEST="$CASCADE/manifest.json"
PROTOCOL="experiments/weighted_astar_v1/simplified_cascade_protocol.py"
RUNNER="experiments/weighted_astar_v1/run_syntheseus_retrostar_pilot.py"
STOCK="/home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt"
MODEL_MANIFEST="work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json"

if [[ "$NUM_SHARDS" -ne 2 || "$SHARD" -lt 0 || "$SHARD" -ge "$NUM_SHARDS" ]]; then
  echo "Phase-20 requires NUM_SHARDS=2 and SHARD=0/1" >&2
  exit 2
fi

if [[ "$STAGE" -eq 2 ]]; then
  NAME="retrostar_global"
  PROBABILITY_MODE="global_softmax"
  CACHE="$BASE/cache_original_learned_global"
  SOURCE_ARGS=()
elif [[ "$STAGE" -eq 3 ]]; then
  NAME="retrostar_branch_conditional"
  PROBABILITY_MODE="branch_conditional_max"
  CACHE="$CASCADE/cache_retrostar_branch_conditional/shard_${SHARD}_of_${NUM_SHARDS}"
  SOURCE_ARGS=(
    --source-summary "$CASCADE/retrostar_global/shard_${SHARD}_of_${NUM_SHARDS}/locked_summary.json"
    --source-execution-manifest "$CASCADE/retrostar_global/shard_${SHARD}_of_${NUM_SHARDS}/execution_manifest.json"
  )
else
  echo "STAGE must be 2 or 3" >&2
  exit 2
fi

OUT="$CASCADE/$NAME/shard_${SHARD}_of_${NUM_SHARDS}"
INPUT="$OUT/input_targets.jsonl"
EXECUTION_MANIFEST="$OUT/execution_manifest.json"
RAW_OUT="$OUT/raw_runner"
LOCKED_SUMMARY="$OUT/locked_summary.json"
mkdir -p "$OUT" "$RAW_OUT" "$CACHE"

python -u "$PROTOCOL" prepare \
  --stage "$STAGE" \
  --manifest "$MANIFEST" \
  --shard-index "$SHARD" \
  --num-shards "$NUM_SHARDS" \
  "${SOURCE_ARGS[@]}" \
  --repo-root . \
  --output-targets "$INPUT" \
  --output-manifest "$EXECUTION_MANIFEST" \
  | tee -a "$OUT/protocol.log"

RECORDS="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["input_targets"]["records"])' "$EXECUTION_MANIFEST")"
if [[ "$RECORDS" -gt 0 ]]; then
  PYTHONPATH="/home/lyq/deepseek/syntheseus-v0.8.0:${PYTHONPATH:-}" \
  CUDA_VISIBLE_DEVICES="$GPU" python -u "$RUNNER" \
    --targets "$INPUT" \
    --stock "$STOCK" \
    --manifest "$MODEL_MANIFEST" \
    --cache-dir "$CACHE" \
    --output-dir "$RAW_OUT" \
    --device cuda:0 \
    --max-targets 100000 \
    --model-call-limit 100 \
    --time-limit-seconds 300 \
    --branch-mode dual \
    --probability-mode "$PROBABILITY_MODE" \
    --seed 42 \
    2>&1 | tee -a "$OUT/run.log"
  RAW_ARGS=(--raw-summary "$RAW_OUT/summary.json")
else
  RAW_ARGS=()
fi

python -u "$PROTOCOL" finalize \
  --manifest "$MANIFEST" \
  --execution-manifest "$EXECUTION_MANIFEST" \
  "${RAW_ARGS[@]}" \
  --repo-root . \
  --output "$LOCKED_SUMMARY" \
  | tee -a "$OUT/protocol.log"
