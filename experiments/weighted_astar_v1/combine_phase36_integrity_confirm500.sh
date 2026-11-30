#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

BASE="work/weighted_astar_paroutes_n5/simplified_confirm500_v1"
NUM_SHARDS="${NUM_SHARDS:-6}"
PHASE36="$BASE/phase36_integrity_v1_${NUM_SHARDS}shards"

SHARD_ARGS=()
for ((shard=0; shard<NUM_SHARDS; shard++)); do
  SHARD_ARGS+=(
    --shard
    "$PHASE36/weighted_astar/shard_${shard}_of_${NUM_SHARDS}/raw_runner/summary.json"
  )
done

python -u experiments/weighted_astar_v1/combine_phase36_integrity_confirm500.py \
  --targets "$BASE/targets.jsonl" \
  --num-shards "$NUM_SHARDS" \
  "${SHARD_ARGS[@]}" \
  --output "$PHASE36/weighted_astar/summary.json" \
  | tee "$PHASE36/weighted_astar/combine.log"

sha256sum "$PHASE36/weighted_astar/summary.json"
