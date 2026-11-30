#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:-0}"
BASE="work/weighted_astar_paroutes_n5/simplified_confirm500_v1"
OUT="work/weighted_astar_paroutes_n5/phase36_integrity_v1/smoke"
NEW_CACHE="work/weighted_astar_paroutes_n5/phase36_integrity_v1/cache_smoke"
LEGACY_CACHE="$BASE/cache_simplified_generator_balanced"

python experiments/weighted_astar_v1/smoke_test_integrity_expander.py
mkdir -p "$OUT" "$NEW_CACHE"

CUDA_VISIBLE_DEVICES="$GPU" python -u \
  experiments/weighted_astar_v1/run_integrity_weighted_astar_pilot.py \
  --targets "$BASE/targets.jsonl" \
  --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
  --manifest work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json \
  --cache-dir "$NEW_CACHE" \
  --legacy-cache-dir "$LEGACY_CACHE" \
  --output-dir "$OUT/raw_runner" \
  --claim-policy PHASE36_INTEGRITY_ENGINEERING_SMOKE_ONLY \
  --device cuda:0 \
  --max-targets 1 \
  2>&1 | tee "$OUT/run.log"
