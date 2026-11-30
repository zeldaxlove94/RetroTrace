#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

BASE="work/weighted_astar_paroutes_n5/simplified_confirm500_v1"
OUT="$BASE/retrostar_single_stage_v1"
PROTOCOL="experiments/weighted_astar_v1/retrostar_confirm500_protocol.py"

python -u "$PROTOCOL" combine \
  --manifest "$OUT/protocol_manifest.json" \
  --targets "$BASE/targets.jsonl" \
  --summary "$OUT/shard_0_of_2/raw_runner/summary.json" \
  --summary "$OUT/shard_1_of_2/raw_runner/summary.json" \
  --repo-root . \
  --output "$OUT/summary.json" \
  | tee "$OUT/combine.log"

python -u "$PROTOCOL" compare \
  --retrostar-summary "$OUT/summary.json" \
  --cascade-comparison "$BASE/simplified_cascade_v1/comparison.json" \
  --output "$OUT/paired_comparison.json" \
  | tee "$OUT/compare.log"

echo "Retro*-0 summary: $OUT/summary.json"
echo "Paired comparison: $OUT/paired_comparison.json"
