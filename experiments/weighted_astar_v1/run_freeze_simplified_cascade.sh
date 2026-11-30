#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

BASE="work/weighted_astar_paroutes_n5/simplified_confirm500_v1"
OUT="$BASE/simplified_cascade_v1"
mkdir -p "$OUT"

python -u experiments/weighted_astar_v1/simplified_cascade_protocol.py freeze \
  --phase19-manifest "$BASE/manifest.json" \
  --phase19-comparison "$BASE/comparison.json" \
  --targets "$BASE/targets.jsonl" \
  --original-summary "$BASE/original_learned_global/locked_summary.json" \
  --simplified-summary "$BASE/simplified_generator_balanced/locked_summary.json" \
  --expected-phase19-manifest-sha256 8245a3ce1f05b31c343af67ab5c12cdbd7e8901de355b7fb5f52bc278e4d2f75 \
  --expected-phase19-comparison-sha256 166cef105168115bacd2761bcb1d5f04b7c879e7c9b5b0cf208eea32c6f1d876 \
  --expected-original-summary-sha256 0413ec5c36ee869f10ad24c4fb11414db78d8b175849630295d4a3f829f79293 \
  --expected-simplified-summary-sha256 391b7e9376f430f62b2607e69d2334d18da6fca0a5cf9fb40bfe6890c8315b2d \
  --repo-root . \
  --output-dir "$OUT" \
  | tee "$OUT/freeze.log"
