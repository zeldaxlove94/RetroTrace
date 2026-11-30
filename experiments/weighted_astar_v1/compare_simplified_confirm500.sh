#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

BASE="work/weighted_astar_paroutes_n5/simplified_confirm500_v1"

python -u experiments/weighted_astar_v1/simplified_policy_confirm_protocol.py compare \
  --manifest "$BASE/manifest.json" \
  --original-summary "$BASE/original_learned_global/locked_summary.json" \
  --simplified-summary "$BASE/simplified_generator_balanced/locked_summary.json" \
  --repo-root . \
  --output "$BASE/comparison.json" \
  | tee "$BASE/comparison.log"
