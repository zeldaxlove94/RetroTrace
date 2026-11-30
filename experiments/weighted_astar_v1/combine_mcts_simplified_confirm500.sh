#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

BASE="work/weighted_astar_paroutes_n5/simplified_confirm500_v1"
OUT="$BASE/mcts_first_solution_v1"

python -u experiments/weighted_astar_v1/combine_mcts_dev50.py \
  --targets "$BASE/targets.jsonl" \
  --summary "$OUT/shard_0_of_2/raw_runner/summary.json" \
  --summary "$OUT/shard_1_of_2/raw_runner/summary.json" \
  --require-stop-on-first-solution \
  --expected-records 500 \
  --expected-claim-policy PAROUTES_FIXED_CONFIRMATORY500_MCTS_BASELINE \
  --output-schema dgta-syntheseus-mcts-confirmatory500-combined-v1 \
  --output "$OUT/summary.json" \
  | tee "$OUT/combine.log"

echo "Combined MCTS Confirmatory-500 summary: $OUT/summary.json"
