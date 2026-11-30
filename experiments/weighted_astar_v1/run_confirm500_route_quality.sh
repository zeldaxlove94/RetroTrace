#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

BASE="work/weighted_astar_paroutes_n5/simplified_confirm500_v1"
REFERENCES="${PAROUTES_REFERENCES:-/home/lyq/deepseek/PaRoutes-main/data/ref_routes_n5.json}"
STOCK="/home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt"
OUTPUT="$BASE/route_quality_v1"

python -u experiments/weighted_astar_v1/analyze_confirm500_route_quality.py \
  --base-dir "$BASE" \
  --targets "$BASE/targets.jsonl" \
  --stock "$STOCK" \
  --references "$REFERENCES" \
  --output-dir "$OUTPUT" \
  | tee "$OUTPUT.log"

echo "Route-quality audit complete: $OUTPUT/summary.json"
