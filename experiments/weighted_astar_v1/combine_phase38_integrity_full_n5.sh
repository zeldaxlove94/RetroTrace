#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

BASE="work/weighted_astar_paroutes_n5/full_n5_final_v1/phase38_integrity_full_n5_v1"

python experiments/weighted_astar_v1/combine_phase38_integrity_full_n5.py \
  --root "$BASE" \
  --output "$BASE/summary.json" \
  --per-target "$BASE/per_target.jsonl"

sha256sum "$BASE/summary.json" "$BASE/per_target.jsonl"
