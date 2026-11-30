#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:-0}"
SHARD="${SHARD:?Set SHARD=0,1,2,3}"
NUM_SHARDS=4
BASE="work/weighted_astar_paroutes_n5/full_n5_final_v1"
TARGETS="$BASE/targets.jsonl"
STOCK="/home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt"
MODEL_MANIFEST="work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json"
OUT="$BASE/stage1/shard_${SHARD}_of_${NUM_SHARDS}"
CACHE="$OUT/cache"
RAW="$OUT/raw_runner"

if [[ "$SHARD" -lt 0 || "$SHARD" -ge "$NUM_SHARDS" ]]; then
  echo "SHARD must be 0, 1, 2, or 3" >&2
  exit 2
fi
if [[ ! -f "$BASE/freeze_manifest.json" || ! -f "$TARGETS" ]]; then
  echo "Run prepare_full_n5_final.py first" >&2
  exit 2
fi

mkdir -p "$CACHE" "$RAW"
CACHE_FILES="$(find "$CACHE" -type f | wc -l)"
RESULT_FILES="$(find "$RAW/targets" -type f -name '*.json' 2>/dev/null | wc -l || true)"
if [[ "$RESULT_FILES" -eq 0 && "$CACHE_FILES" -ne 0 ]]; then
  echo "Refusing dirty initial cache: $CACHE has $CACHE_FILES files without results" >&2
  exit 3
fi

CUDA_VISIBLE_DEVICES="$GPU" python -u \
  experiments/weighted_astar_v1/run_weighted_astar_pilot.py \
  --targets "$TARGETS" \
  --stock "$STOCK" \
  --manifest "$MODEL_MANIFEST" \
  --cache-dir "$CACHE" \
  --output-dir "$RAW" \
  --claim-policy STANDARD_PAROUTES_N5_FINAL_EVALUATION \
  --device cuda:0 \
  --max-targets 10000 \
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

echo "Completed full n5 Stage-1 shard $SHARD: $RAW/summary.json"
