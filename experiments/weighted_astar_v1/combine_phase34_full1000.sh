#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
BASE="work/weighted_astar_chembl1000_v1"

python -u experiments/weighted_astar_v1/combine_phase34_chembl_results.py \
  --freeze-manifest "$BASE/freeze_manifest.json" \
  --targets "$BASE/frozen_assets/targets.jsonl" \
  --stage-dir "$BASE/full1000/stage1" \
  --num-shards 4 \
  --expected-records 1000 \
  --expected-shard-records 250 \
  --claim-policy STANDARD_CHEMBL1000_FROZEN_GENERALIZATION_EVALUATION \
  --run-role full1000 \
  --output "$BASE/full1000_summary.json" \
  --per-target "$BASE/full1000_per_target.jsonl"

sha256sum "$BASE/full1000_summary.json" "$BASE/full1000_per_target.jsonl"
