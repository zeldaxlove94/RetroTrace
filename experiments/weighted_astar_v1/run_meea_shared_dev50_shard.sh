#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:-0}"
SHARD="${SHARD:-0}"
NUM_SHARDS=2
BASE="work/weighted_astar_paroutes_n5"
OUT="$BASE/meea_shared_dev50_v1/shard_${SHARD}_of_${NUM_SHARDS}"
RUNNER="experiments/weighted_astar_v1/run_meea_shared_heuristic_pilot.py"

if [[ "$SHARD" -lt 0 || "$SHARD" -ge "$NUM_SHARDS" ]]; then
  echo "SHARD must be 0 or 1" >&2
  exit 2
fi

mkdir -p "$OUT/cache"
CUDA_VISIBLE_DEVICES="$GPU" python -u "$RUNNER" \
  --targets "$BASE/dev_targets.jsonl" \
  --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
  --manifest "$BASE/model_manifest_ablation_v1.json" \
  --cache-dir "$OUT/cache" \
  --output-dir "$OUT" \
  --device cuda:0 \
  --max-targets 50 \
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

echo "MEEA*-style dev50 shard complete: $OUT/summary.json"
