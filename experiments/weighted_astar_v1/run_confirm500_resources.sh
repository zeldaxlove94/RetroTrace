#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

BASE="work/weighted_astar_paroutes_n5/simplified_confirm500_v1"
OUTPUT="$BASE/resource_failure_audit_v1"

python -u experiments/weighted_astar_v1/analyze_confirm500_resources.py \
  --targets "$BASE/targets.jsonl" \
  --weighted-summary "$BASE/simplified_generator_balanced/locked_summary.json" \
  --phase19-comparison "$BASE/comparison.json" \
  --mcts-summary "$BASE/mcts_first_solution_v1/summary.json" \
  --meea-summary "$BASE/meea_shared_v1/summary.json" \
  --cascade-comparison "$BASE/simplified_cascade_v1/comparison.json" \
  --route-quality-summary "$BASE/route_quality_v1/summary.json" \
  --output-dir "$OUTPUT" \
  | tee "$OUTPUT.log"

echo "Resource/failure audit complete: $OUTPUT/summary.json"
