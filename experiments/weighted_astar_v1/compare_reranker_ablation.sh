#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

BASE="work/weighted_astar_paroutes_n5/reranker_ablation_v1"

python -u experiments/weighted_astar_v1/locked1000_reranker_ablation_protocol.py compare \
  --manifest "$BASE/manifest.json" \
  --learned-balanced-summary "$BASE/learned_balanced/locked_summary.json" \
  --generator-balanced-summary "$BASE/generator_balanced/locked_summary.json" \
  --learned-global-summary work/weighted_astar_paroutes_n5/locked_eval_v1/weighted_astar/shard_0_of_2/summary.json \
  --learned-global-summary work/weighted_astar_paroutes_n5/locked_eval_v1/weighted_astar/shard_1_of_2/summary.json \
  --learned-global-summary work/weighted_astar_paroutes_n5/confirmatory500_v1/weighted_astar/shard_0_of_2/summary.json \
  --learned-global-summary work/weighted_astar_paroutes_n5/confirmatory500_v1/weighted_astar/shard_1_of_2/summary.json \
  --repo-root . \
  --output "$BASE/comparison.json" \
  | tee "$BASE/comparison.log"
