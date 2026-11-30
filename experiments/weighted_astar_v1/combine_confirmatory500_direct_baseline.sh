#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

BASE="work/weighted_astar_paroutes_n5/confirmatory500_v1"
OUT="$BASE/direct_retrostar_baseline"

python -u experiments/weighted_astar_v1/direct_retrostar_baseline_protocol.py \
  combine-final \
  --direct-shard-summary "$OUT/final_shards/shard_0_of_2.json" \
  --direct-shard-summary "$OUT/final_shards/shard_1_of_2.json" \
  --stage1-summary "$BASE/weighted_astar/shard_0_of_2/summary.json" \
  --stage1-summary "$BASE/weighted_astar/shard_1_of_2/summary.json" \
  --stage2-summary "$BASE/retrostar_global/shard_0_of_2/locked_summary.json" \
  --stage2-summary "$BASE/retrostar_global/shard_1_of_2/locked_summary.json" \
  --stage3-summary "$BASE/retrostar_branch_conditional/shard_0_of_2/locked_summary.json" \
  --stage3-summary "$BASE/retrostar_branch_conditional/shard_1_of_2/locked_summary.json" \
  --output "$OUT/comparison.json" \
  | tee "$OUT/comparison.log"
