#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

P15="work/weighted_astar_paroutes_n5/locked1000_candidate_budget_v1"
BASE="work/weighted_astar_paroutes_n5/candidate_budget_confirm_v1"
PROTOCOL="experiments/weighted_astar_v1/locked1000_candidate_budget_confirm_protocol.py"

python -u "$PROTOCOL" compare \
  --manifest "$BASE/manifest.json" \
  --product10-summary "$BASE/product_10/locked_summary.json" \
  --edit10-summary "$BASE/edit_10/locked_summary.json" \
  --dual-summary work/weighted_astar_paroutes_n5/locked_eval_v1/weighted_astar/shard_0_of_2/summary.json \
  --dual-summary work/weighted_astar_paroutes_n5/locked_eval_v1/weighted_astar/shard_1_of_2/summary.json \
  --dual-summary work/weighted_astar_paroutes_n5/confirmatory500_v1/weighted_astar/shard_0_of_2/summary.json \
  --dual-summary work/weighted_astar_paroutes_n5/confirmatory500_v1/weighted_astar/shard_1_of_2/summary.json \
  --repo-root . \
  --output "$BASE/comparison_200.json" \
  | tee "$BASE/comparison_200.log"

python -u "$PROTOCOL" combine \
  --phase15-comparison "$P15/comparison.json" \
  --confirm-comparison "$BASE/comparison_200.json" \
  --output "$BASE/comparison_400.json" \
  | tee "$BASE/comparison_400.log"
