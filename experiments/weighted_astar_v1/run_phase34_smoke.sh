#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:-0}"
BASE="work/weighted_astar_chembl1000_v1"
FREEZE="$BASE/freeze_manifest.json"
TARGETS="$BASE/frozen_assets/targets.jsonl"
STOCK="$BASE/assets/origin_dict.csv"
MODEL_MANIFEST="work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json"
OUT="$BASE/smoke_v1"

[[ -f "$FREEZE" ]] || { echo "Run run_freeze_phase34_chembl1000.sh first" >&2; exit 2; }
SMOKE_ID="$(python -c 'import json; print(json.load(open("work/weighted_astar_chembl1000_v1/freeze_manifest.json"))["assets"]["smoke_target"]["target_id"])')"
mkdir -p "$OUT/cache" "$OUT/raw_runner"

CUDA_VISIBLE_DEVICES="$GPU" python -u \
  experiments/weighted_astar_v1/run_weighted_astar_pilot.py \
  --targets "$TARGETS" \
  --target-id "$SMOKE_ID" \
  --stock "$STOCK" \
  --manifest "$MODEL_MANIFEST" \
  --cache-dir "$OUT/cache" \
  --output-dir "$OUT/raw_runner" \
  --claim-policy PHASE34_CHEMBL1000_ENGINEERING_SMOKE_ONLY \
  --device cuda:0 \
  --max-targets 1000 \
  --weight 1.5 \
  --heuristic complexity \
  --step-penalty 0.0 \
  --max-expansions 100 \
  --max-expansion-requests 100 \
  --time-limit-seconds 300 \
  --atom-threshold 0.85 \
  --candidates-per-branch 5 \
  --num-beams 5 \
  --max-input-length 1024 \
  --max-new-tokens 256 \
  --branch-mode dual \
  --probability-mode branch_balanced \
  --ranking-mode generator_score \
  --seed 42 \
  2>&1 | tee -a "$OUT/run.log"
