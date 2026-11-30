#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

BASE="work/weighted_astar_paroutes_n5/simplified_confirm500_v1"
MCTS="$BASE/mcts_first_solution_v1"

python -u experiments/weighted_astar_v1/compare_mcts_confirm500.py \
  --mcts-summary "$MCTS/summary.json" \
  --cascade-comparison "$BASE/simplified_cascade_v1/comparison.json" \
  --output "$MCTS/paired_comparison.json" \
  | tee "$MCTS/paired_comparison.log"

echo "Paired MCTS comparison: $MCTS/paired_comparison.json"
