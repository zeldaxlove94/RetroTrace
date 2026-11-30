#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:-0}"
SHARD="${SHARD:-0}"
NUM_SHARDS="${NUM_SHARDS:-2}"
STAGE="${STAGE:-2}"
EXPECTED_PARENT_RECORDS="${EXPECTED_PARENT_RECORDS:-250}"
BASE="work/weighted_astar_paroutes_n5/locked_eval_v1"
LOCK="$BASE/lock_manifest.json"
TARGETS="$BASE/locked_targets.jsonl"
STOCK="/home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt"
MODEL_MANIFEST="work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json"
PROTOCOL="experiments/weighted_astar_v1/locked_fallback_protocol.py"
WRAPPER="experiments/weighted_astar_v1/run_locked_retrostar_fallback_shard.sh"
RUNNER="experiments/weighted_astar_v1/run_syntheseus_retrostar_pilot.py"

if [[ "$NUM_SHARDS" -ne 2 ]]; then
  echo "Locked Pilot-500 requires NUM_SHARDS=2" >&2
  exit 2
fi
if [[ "$SHARD" -lt 0 || "$SHARD" -ge "$NUM_SHARDS" ]]; then
  echo "SHARD must be in [0, NUM_SHARDS)" >&2
  exit 2
fi

if [[ "$STAGE" -eq 2 ]]; then
  NAME="retrostar_global"
  SOURCE_SUMMARY="$BASE/weighted_astar/shard_${SHARD}_of_${NUM_SHARDS}/summary.json"
  SOURCE_MANIFEST_ARGS=()
  PROBABILITY_MODE="global_softmax"
  CACHE="$BASE/cache_weighted_astar/shard_${SHARD}_of_${NUM_SHARDS}"
  if [[ "$SHARD" -eq 0 ]]; then
    EXPECTED_FAILURES=79
    EXPECTED_SOURCE_SHA256="69cebfb8fd72a41659f21cda2a934d9e1499ce0283c61ad57af6b5057bcb9954"
  else
    EXPECTED_FAILURES=95
    EXPECTED_SOURCE_SHA256="fe05a49bcf81d2fbdeceb5bafbeb629c423eca34c6da0d750fae124ef0e03e55"
  fi
  EXPECTED_SOURCE_ARGS=(
    --expected-failures "$EXPECTED_FAILURES"
    --expected-source-summary-sha256 "$EXPECTED_SOURCE_SHA256"
  )
elif [[ "$STAGE" -eq 3 ]]; then
  NAME="retrostar_branch_conditional"
  SOURCE_SUMMARY="$BASE/retrostar_global/shard_${SHARD}_of_${NUM_SHARDS}/locked_summary.json"
  SOURCE_EXECUTION_MANIFEST="$BASE/retrostar_global/shard_${SHARD}_of_${NUM_SHARDS}/execution_manifest.json"
  SOURCE_MANIFEST_ARGS=(--source-execution-manifest "$SOURCE_EXECUTION_MANIFEST")
  PROBABILITY_MODE="branch_conditional_max"
  CACHE="$BASE/cache_retrostar_branch_conditional/shard_${SHARD}_of_${NUM_SHARDS}"
  EXPECTED_SOURCE_ARGS=()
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
  "${EXPECTED_SOURCE_ARGS[@]}" \
  --expected-parent-records "$EXPECTED_PARENT_RECORDS" \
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

