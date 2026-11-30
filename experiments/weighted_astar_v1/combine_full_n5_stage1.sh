#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
BASE="work/weighted_astar_paroutes_n5/full_n5_final_v1"

python -u experiments/weighted_astar_v1/combine_full_n5_stage1.py \
  --root "$BASE" \
  --output "$BASE/stage1_summary.json" \
  --per-target "$BASE/stage1_per_target.jsonl" \
  | tee "$BASE/stage1_combine.log"

sha256sum "$BASE/stage1_summary.json" "$BASE/stage1_per_target.jsonl"
