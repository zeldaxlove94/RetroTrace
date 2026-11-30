#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

BASE="work/weighted_astar_paroutes_n5"
OUT="$BASE/meea_shared_dev50_v1"

python -u experiments/weighted_astar_v1/combine_meea_shared_dev50.py \
  --targets "$BASE/dev_targets.jsonl" \
  --summary "$OUT/shard_0_of_2/summary.json" \
  --summary "$OUT/shard_1_of_2/summary.json" \
  --output "$OUT/summary.json" \
  | tee "$OUT/combine.log"

echo "Combined MEEA*-style dev50 summary: $OUT/summary.json"
