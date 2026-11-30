#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

BASE="work/weighted_astar_paroutes_n5/simplified_confirm500_v1"
MEEA="$BASE/meea_shared_v1"

python -u experiments/weighted_astar_v1/compare_meea_confirm500.py \
  --meea-summary "$MEEA/summary.json" \
  --mcts-summary "$BASE/mcts_first_solution_v1/summary.json" \
  --cascade-comparison "$BASE/simplified_cascade_v1/comparison.json" \
  --lock-manifest "$BASE/manifest.json" \
  --output "$MEEA/paired_comparison.json" \
  | tee "$MEEA/paired_comparison.log"

echo "Paired MEEA*-style comparison: $MEEA/paired_comparison.json"
