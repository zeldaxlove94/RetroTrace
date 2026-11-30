#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:-0}"
SHARD="${SHARD:?Set SHARD index}"
NUM_SHARDS="${NUM_SHARDS:-12}"
STOP_AFTER="${STOP_AFTER:-0}"
FULL_ROOT="work/weighted_astar_paroutes_n5/full_n5_final_v1"
BASE="$FULL_ROOT/phase38_integrity_full_n5_v1"
OUT="$BASE/stage1/shard_${SHARD}_of_${NUM_SHARDS}"
NEW_CACHE="$BASE/cache/shard_${SHARD}_of_${NUM_SHARDS}"

if [[ "$NUM_SHARDS" -ne 12 ]]; then
  echo "Phase 38 is frozen to NUM_SHARDS=12" >&2
  exit 2
fi
if [[ "$SHARD" -lt 0 || "$SHARD" -ge "$NUM_SHARDS" ]]; then
  echo "SHARD must be in [0, 12)" >&2
  exit 2
fi
[[ -f "$BASE/freeze_manifest.json" ]] || { echo "Run run_freeze_phase38_integrity_full_n5.sh first" >&2; exit 2; }

LEGACY_SHARD=$((SHARD % 4))
LEGACY_CACHE="$FULL_ROOT/stage1/shard_${LEGACY_SHARD}_of_4/cache"
[[ -d "$LEGACY_CACHE" ]] || { echo "Missing legacy raw cache: $LEGACY_CACHE" >&2; exit 2; }

mkdir -p "$OUT" "$NEW_CACHE"
EXTRA_ARGS=()
if [[ "$STOP_AFTER" -gt 0 ]]; then
  EXTRA_ARGS+=(--stop-after "$STOP_AFTER")
fi

CUDA_VISIBLE_DEVICES="$GPU" python -u \
  experiments/weighted_astar_v1/run_integrity_weighted_astar_pilot.py \
  --targets "$FULL_ROOT/targets.jsonl" \
  --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
  --manifest work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json \
  --cache-dir "$NEW_CACHE" \
  --legacy-cache-dir "$LEGACY_CACHE" \
  --output-dir "$OUT/raw_runner" \
  --claim-policy PHASE36_INTEGRITY_CORRECTED_PAROUTES_N5_FINAL \
  --device cuda:0 \
  --max-targets 10000 \
  --num-shards "$NUM_SHARDS" \
  --shard-index "$SHARD" \
  "${EXTRA_ARGS[@]}" \
  2>&1 | tee -a "$OUT/run.log"
