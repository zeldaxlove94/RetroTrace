#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

BASE="work/weighted_astar_paroutes_n5"
PHASE="$BASE/stochastic_dev50_v1"
mkdir -p "$PHASE/analysis"

python -u experiments/weighted_astar_v1/compare_stochastic_dev50.py \
  --targets "$BASE/dev_targets.jsonl" \
  --mcts-summary "42=$BASE/mcts_dev50_first_solution_v1/summary.json" \
  --mcts-summary "7=$PHASE/mcts/seed_7/summary.json" \
  --mcts-summary "2026=$PHASE/mcts/seed_2026/summary.json" \
  --meea-summary "42=$BASE/meea_shared_dev50_v1/summary.json" \
  --meea-summary "7=$PHASE/meea/seed_7/summary.json" \
  --meea-summary "2026=$PHASE/meea/seed_2026/summary.json" \
  --output-dir "$PHASE/analysis" \
  | tee "$PHASE/analysis/compare.log"

echo "Stochastic stability audit: $PHASE/analysis/summary.json"
