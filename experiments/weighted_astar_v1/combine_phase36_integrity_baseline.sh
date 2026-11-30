#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

METHOD="${METHOD:?Set METHOD=meea, retrostar, or mcts}"
NUM_SHARDS="${NUM_SHARDS:-6}"
BASE="work/weighted_astar_paroutes_n5/simplified_confirm500_v1"
PHASE36="$BASE/phase36_integrity_v1_${NUM_SHARDS}shards"
METHOD_ROOT="$PHASE36/baselines/$METHOD"

SHARD_ARGS=()
for ((shard=0; shard<NUM_SHARDS; shard++)); do
  SHARD_ARGS+=(
    --shard
    "$METHOD_ROOT/shard_${shard}_of_${NUM_SHARDS}/raw_runner/summary.json"
  )
done

python -u experiments/weighted_astar_v1/combine_phase36_integrity_baseline.py \
  --method "$METHOD" \
  --targets "$BASE/targets.jsonl" \
  --num-shards "$NUM_SHARDS" \
  "${SHARD_ARGS[@]}" \
  --output "$METHOD_ROOT/summary.json" \
  | tee "$METHOD_ROOT/combine.log"

sha256sum "$METHOD_ROOT/summary.json"
