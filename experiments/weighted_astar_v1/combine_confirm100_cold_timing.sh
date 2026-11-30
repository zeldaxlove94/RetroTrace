#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
BASE="work/weighted_astar_paroutes_n5/confirm100_cold_timing_v1"

python -u experiments/weighted_astar_v1/analyze_confirm100_cold_timing.py \
  --root "$BASE" \
  --output "$BASE/summary.json" \
  --per-target-csv "$BASE/per_target_timing.csv" \
  | tee "$BASE/analyze.log"

sha256sum "$BASE/summary.json" "$BASE/per_target_timing.csv"
