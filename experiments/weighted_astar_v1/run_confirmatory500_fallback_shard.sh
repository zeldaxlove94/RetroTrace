#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:-0}"
SHARD="${SHARD:-0}"
NUM_SHARDS="${NUM_SHARDS:-2}"
STAGE="${STAGE:-2}"
BASE="work/weighted_astar_paroutes_n5/confirmatory500_v1"
LOCK="$BASE/lock_manifest.json"
TARGETS="$BASE/locked_targets.jsonl"
STOCK="/home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt"
MODEL_MANIFEST="work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json"
PROTOCOL="experiments/weighted_astar_v1/locked_fallback_protocol.py"
WRAPPER="experiments/weighted_astar_v1/run_confirmatory500_fallback_shard.sh"
RUNNER="experiments/weighted_astar_v1/run_syntheseus_retrostar_pilot.py"

if [[ "$NUM_SHARDS" -ne 2 || "$SHARD" -lt 0 || "$SHARD" -ge "$NUM_SHARDS" ]]; then
  echo "Confirmatory-500 requires NUM_SHARDS=2 and SHARD=0/1" >&2
  exit 2
fi

if [[ "$STAGE" -eq 2 ]]; then
  NAME="retrostar_global"
  SOURCE_SUMMARY="$BASE/weighted_astar/shard_${SHARD}_of_${NUM_SHARDS}/summary.json"
  SOURCE_MANIFEST_ARGS=()
  PROBABILITY_MODE="global_softmax"
  CACHE="$BASE/cache_weighted_astar/shard_${SHARD}_of_${NUM_SHARDS}"
elif [[ "$STAGE" -eq 3 ]]; then
  NAME="retrostar_branch_conditional"
  SOURCE_SUMMARY="$BASE/retrostar_global/shard_${SHARD}_of_${NUM_SHARDS}/locked_summary.json"
  SOURCE_EXECUTION_MANIFEST="$BASE/retrostar_global/shard_${SHARD}_of_${NUM_SHARDS}/execution_manifest.json"
  SOURCE_MANIFEST_ARGS=(--source-execution-manifest "$SOURCE_EXECUTION_MANIFEST")
  PROBABILITY_MODE="branch_conditional_max"
  CACHE="$BASE/cache_retrostar_branch_conditional/shard_${SHARD}_of_${NUM_SHARDS}"
else
  echo "STAGE must be 2 or 3" >&2
  exit 2
fi

OUT="$BASE/$NAME/shard_${SHARD}_of_${NUM_SHARDS}"
INPUT="$OUT/input_targets.jsonl"
EXECUTION_MANIFEST="$OUT/execution_manifest.json"
RAW_OUT="$OUT/raw_runner"
LOCKED_SUMMARY="$OUT/locked_summary.json"
mkdir -p "$OUT" "$RAW_OUT" "$CACHE"

python -u "$PROTOCOL" prepare \
  --stage "$STAGE" \
  --lock-manifest "$LOCK" \
  --locked-targets "$TARGETS" \
  --source-summary "$SOURCE_SUMMARY" \
  "${SOURCE_MANIFEST_ARGS[@]}" \
  --expected-parent-records 250 \
  --output-targets "$INPUT" \
  --output-manifest "$EXECUTION_MANIFEST" \
  --wrapper "$WRAPPER" \
  | tee -a "$OUT/protocol.log"

RECORDS="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["input_targets"]["records"])' "$EXECUTION_MANIFEST")"
if [[ "$RECORDS" -eq 0 ]]; then
  python -u "$PROTOCOL" finalize-empty \
    --execution-manifest "$EXECUTION_MANIFEST" \
    --output "$LOCKED_SUMMARY" \
    | tee -a "$OUT/protocol.log"
  exit 0
fi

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

python -u "$PROTOCOL" finalize \
  --execution-manifest "$EXECUTION_MANIFEST" \
  --raw-summary "$RAW_OUT/summary.json" \
  --output "$LOCKED_SUMMARY" \
  | tee -a "$OUT/protocol.log"
