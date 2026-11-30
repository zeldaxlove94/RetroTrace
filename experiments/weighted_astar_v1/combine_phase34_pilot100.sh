#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
BASE="work/weighted_astar_chembl1000_v1"

python -u experiments/weighted_astar_v1/combine_phase34_chembl_results.py \
  --freeze-manifest "$BASE/freeze_manifest.json" \
  --targets "$BASE/frozen_assets/pilot100_targets.jsonl" \
  --stage-dir "$BASE/pilot100" \
  --num-shards 2 \
  --expected-records 100 \
  --expected-shard-records 50 \
  --claim-policy PHASE34_CHEMBL1000_LOCKED_PILOT_ONLY \
  --run-role pilot100 \
  --output "$BASE/pilot100_summary.json" \
  --per-target "$BASE/pilot100_per_target.jsonl"

sha256sum "$BASE/pilot100_summary.json" "$BASE/pilot100_per_target.jsonl"
