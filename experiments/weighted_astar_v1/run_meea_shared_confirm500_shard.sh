#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:-0}"
SHARD="${SHARD:-0}"
NUM_SHARDS=2
BASE="work/weighted_astar_paroutes_n5/simplified_confirm500_v1"
OUT="$BASE/meea_shared_v1/shard_${SHARD}_of_${NUM_SHARDS}"
RUNNER="experiments/weighted_astar_v1/run_meea_shared_heuristic_pilot.py"

if [[ "$SHARD" -lt 0 || "$SHARD" -ge "$NUM_SHARDS" ]]; then
  echo "SHARD must be 0 or 1" >&2
  exit 2
fi

mkdir -p "$OUT/cache"
CUDA_VISIBLE_DEVICES="$GPU" python -u "$RUNNER" \
  --targets "$BASE/targets.jsonl" \
  --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
  --manifest work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json \
  --cache-dir "$OUT/cache" \
  --output-dir "$OUT" \
  --claim-policy POST_HOC_PAIRED_MEEA_BASELINE_ON_FIXED_CONFIRMATORY500 \
  --cache-policy confirmatory_per_shard_persistent_cache \
  --device cuda:0 \
  --max-targets 500 \
  --num-shards "$NUM_SHARDS" \
  --shard-index "$SHARD" \
  --simulations 100 \
  --cpuct 4.0 \
  --heuristic complexity \
  --step-penalty 0.0 \
  --max-expansions 100 \
  --max-expansion-requests 100 \
  --time-limit-seconds 300 \
  --atom-threshold 0.85 \
  --candidates-per-branch 5 \
  --num-beams 5 \
  --seed 42 \
  2>&1 | tee -a "$OUT/run.log"

echo "MEEA*-style Confirmatory-500 shard complete: $OUT/summary.json"

\n
