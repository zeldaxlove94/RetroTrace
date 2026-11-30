#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:-0}"
SHARD="${SHARD:?Set SHARD index}"
NUM_SHARDS="${NUM_SHARDS:-6}"
STOP_AFTER="${STOP_AFTER:-0}"
BASE="work/weighted_astar_paroutes_n5/simplified_confirm500_v1"
PHASE36="$BASE/phase36_integrity_v1_${NUM_SHARDS}shards"
OUT="$PHASE36/weighted_astar/shard_${SHARD}_of_${NUM_SHARDS}"
NEW_CACHE="$PHASE36/cache/shard_${SHARD}_of_${NUM_SHARDS}"
LEGACY_CACHE="$BASE/cache_simplified_generator_balanced"

if [[ "$NUM_SHARDS" -lt 1 || "$NUM_SHARDS" -gt 8 ]]; then
  echo "NUM_SHARDS must be in [1, 8]" >&2
  exit 2
fi
if [[ "$SHARD" -lt 0 || "$SHARD" -ge "$NUM_SHARDS" ]]; then
  echo "SHARD must be in [0, NUM_SHARDS)" >&2
  exit 2
fi
[[ -f "$BASE/targets.jsonl" ]] || { echo "Missing frozen Confirmatory-500 targets" >&2; exit 2; }
[[ -d "$LEGACY_CACHE" ]] || { echo "Missing legacy raw cache: $LEGACY_CACHE" >&2; exit 2; }

mkdir -p "$OUT" "$NEW_CACHE"
EXTRA_ARGS=()
if [[ "$STOP_AFTER" -gt 0 ]]; then
  EXTRA_ARGS+=(--stop-after "$STOP_AFTER")
fi

CUDA_VISIBLE_DEVICES="$GPU" python -u \
  experiments/weighted_astar_v1/run_integrity_weighted_astar_pilot.py \
  --targets "$BASE/targets.jsonl" \
  --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
  --manifest work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json \
  --cache-dir "$NEW_CACHE" \
  --legacy-cache-dir "$LEGACY_CACHE" \
  --output-dir "$OUT/raw_runner" \
  --claim-policy PHASE36_INTEGRITY_CORRECTED_CONFIRMATORY500_REEVALUATION \
  --device cuda:0 \
  --max-targets 500 \
  --num-shards "$NUM_SHARDS" \
  --shard-index "$SHARD" \
  "${EXTRA_ARGS[@]}" \
  2>&1 | tee -a "$OUT/run.log"
