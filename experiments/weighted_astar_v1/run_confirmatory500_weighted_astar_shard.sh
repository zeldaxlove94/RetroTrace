#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:-0}"
SHARD="${SHARD:-0}"
NUM_SHARDS="${NUM_SHARDS:-2}"
STOP_AFTER="${STOP_AFTER:-0}"
BASE="work/weighted_astar_paroutes_n5/confirmatory500_v1"
OUT="$BASE/weighted_astar/shard_${SHARD}_of_${NUM_SHARDS}"
CACHE="$BASE/cache_weighted_astar/shard_${SHARD}_of_${NUM_SHARDS}"

if [[ "$NUM_SHARDS" -ne 2 || "$SHARD" -lt 0 || "$SHARD" -ge "$NUM_SHARDS" ]]; then
  echo "Confirmatory-500 requires NUM_SHARDS=2 and SHARD=0/1" >&2
  exit 2
fi

mkdir -p "$OUT" "$CACHE"
EXTRA_ARGS=()
if [[ "$STOP_AFTER" -gt 0 ]]; then
  EXTRA_ARGS+=(--stop-after "$STOP_AFTER")
fi

CUDA_VISIBLE_DEVICES="$GPU" python -u \
  experiments/weighted_astar_v1/run_weighted_astar_pilot.py \
  --targets "$BASE/locked_targets.jsonl" \
  --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
  --manifest work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json \
  --cache-dir "$CACHE" \
  --output-dir "$OUT" \
  --lock-manifest "$BASE/lock_manifest.json" \
  --claim-policy LOCKED_PAROUTES_N5_EVALUATION \
  --device cuda:0 \
  --max-targets 500 \
  --num-shards "$NUM_SHARDS" \
  --shard-index "$SHARD" \
  --weight 1.5 \
  --heuristic complexity \
  --step-penalty 0 \
  --max-expansions 100 \
  --max-expansion-requests 100 \
  --max-depth 0 \
  --time-limit-seconds 300 \
  --branch-mode dual \
  --probability-mode global_softmax \
  --seed 42 \
  "${EXTRA_ARGS[@]}" \
  2>&1 | tee -a "$OUT/pilot.log"
