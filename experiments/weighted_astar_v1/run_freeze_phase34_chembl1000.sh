#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

BASE="work/weighted_astar_chembl1000_v1"
python -u experiments/weighted_astar_v1/prepare_phase34_chembl1000.py \
  --asset-audit "$BASE/frozen_assets/assets_audit.json" \
  --model-manifest work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json \
  --runner experiments/weighted_astar_v1/run_weighted_astar_pilot.py \
  --search-core experiments/weighted_astar_v1/weighted_astar.py \
  --expander experiments/weighted_astar_v1/single_step_expander.py \
  --output "$BASE/freeze_manifest.json" \
  | tee "$BASE/freeze.log"

sha256sum "$BASE/freeze_manifest.json"
