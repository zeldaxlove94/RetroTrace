#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

BASE="work/weighted_astar_paroutes_n5/locked1000_branch_ablation_v1"

python -u experiments/weighted_astar_v1/locked1000_branch_ablation_protocol.py compare \
  --manifest "$BASE/manifest.json" \
  --product-summary "$BASE/product/locked_summary.json" \
  --edit-summary "$BASE/edit/locked_summary.json" \
  --dual-summary work/weighted_astar_paroutes_n5/locked_eval_v1/weighted_astar/shard_0_of_2/summary.json \
  --dual-summary work/weighted_astar_paroutes_n5/locked_eval_v1/weighted_astar/shard_1_of_2/summary.json \
  --dual-summary work/weighted_astar_paroutes_n5/confirmatory500_v1/weighted_astar/shard_0_of_2/summary.json \
  --dual-summary work/weighted_astar_paroutes_n5/confirmatory500_v1/weighted_astar/shard_1_of_2/summary.json \
  --repo-root . \
  --output "$BASE/comparison.json" \
  | tee "$BASE/comparison.log"
