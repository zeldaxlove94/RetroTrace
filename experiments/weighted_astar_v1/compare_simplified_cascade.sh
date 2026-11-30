#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

BASE="work/weighted_astar_paroutes_n5/simplified_confirm500_v1/simplified_cascade_v1"

python -u experiments/weighted_astar_v1/simplified_cascade_protocol.py compare \
  --manifest "$BASE/manifest.json" \
  --stage2-summary "$BASE/retrostar_global/shard_0_of_2/locked_summary.json" \
  --stage2-summary "$BASE/retrostar_global/shard_1_of_2/locked_summary.json" \
  --stage3-summary "$BASE/retrostar_branch_conditional/shard_0_of_2/locked_summary.json" \
  --stage3-summary "$BASE/retrostar_branch_conditional/shard_1_of_2/locked_summary.json" \
  --repo-root . \
  --output "$BASE/comparison.json" \
  | tee "$BASE/comparison.log"
