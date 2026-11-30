#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

BASE="work/weighted_astar_paroutes_n5/simplified_confirm500_v1"
OUT="$BASE/meea_shared_v1"

python -u experiments/weighted_astar_v1/combine_meea_shared_dev50.py \
  --targets "$BASE/targets.jsonl" \
  --summary "$OUT/shard_0_of_2/summary.json" \
  --summary "$OUT/shard_1_of_2/summary.json" \
  --expected-records 500 \
  --expected-claim-policy POST_HOC_PAIRED_MEEA_BASELINE_ON_FIXED_CONFIRMATORY500 \
  --output-schema dgta-meea-shared-heuristic-confirmatory500-combined-v1 \
  --lock-manifest "$BASE/manifest.json" \
  --output "$OUT/summary.json" \
  | tee "$OUT/combine.log"

echo "Combined MEEA*-style Confirmatory-500 summary: $OUT/summary.json"
