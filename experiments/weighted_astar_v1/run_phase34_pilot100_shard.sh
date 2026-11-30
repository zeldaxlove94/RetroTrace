#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:-0}"
SHARD="${SHARD:?Set SHARD=0 or 1}"
NUM_SHARDS=2
BASE="work/weighted_astar_chembl1000_v1"
TARGETS="$BASE/frozen_assets/pilot100_targets.jsonl"
STOCK="$BASE/assets/origin_dict.csv"
MODEL_MANIFEST="work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json"
OUT="$BASE/pilot100/shard_${SHARD}_of_${NUM_SHARDS}"

[[ "$SHARD" == "0" || "$SHARD" == "1" ]] || { echo "SHARD must be 0 or 1" >&2; exit 2; }
[[ -f "$BASE/freeze_manifest.json" ]] || { echo "Freeze Phase 34 first" >&2; exit 2; }
mkdir -p "$OUT/cache" "$OUT/raw_runner"

CUDA_VISIBLE_DEVICES="$GPU" python -u \
  experiments/weighted_astar_v1/run_weighted_astar_pilot.py \
  --targets "$TARGETS" \
  --stock "$STOCK" \
  --manifest "$MODEL_MANIFEST" \
  --cache-dir "$OUT/cache" \
  --output-dir "$OUT/raw_runner" \
  --claim-policy PHASE34_CHEMBL1000_LOCKED_PILOT_ONLY \
  --device cuda:0 \
  --max-targets 100 \
  --num-shards "$NUM_SHARDS" \
  --shard-index "$SHARD" \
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
