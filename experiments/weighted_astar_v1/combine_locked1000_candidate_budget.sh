#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

P14="work/weighted_astar_paroutes_n5/locked1000_branch_ablation_v1"
BASE="work/weighted_astar_paroutes_n5/locked1000_candidate_budget_v1"

python -u experiments/weighted_astar_v1/locked1000_candidate_budget_protocol.py compare \
  --manifest "$BASE/manifest.json" \
  --phase14-comparison "$P14/comparison.json" \
  --product10-summary "$BASE/product_10/locked_summary.json" \
  --edit10-summary "$BASE/edit_10/locked_summary.json" \
  --repo-root . \
  --output "$BASE/comparison.json" \
  | tee "$BASE/comparison.log"
