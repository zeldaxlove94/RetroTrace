#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:-0}"
BASE="work/weighted_astar_paroutes_n5"
OUT="$BASE/meea_shared_smoke_v1"
RUNNER="experiments/weighted_astar_v1/run_meea_shared_heuristic_pilot.py"

python -m py_compile \
  experiments/weighted_astar_v1/meea_shared_heuristic.py \
  experiments/weighted_astar_v1/smoke_test_meea_shared_heuristic.py \
  "$RUNNER"
python experiments/weighted_astar_v1/smoke_test_meea_shared_heuristic.py

mkdir -p "$OUT/cache"
CUDA_VISIBLE_DEVICES="$GPU" python -u "$RUNNER" \
  --targets "$BASE/dev_targets.jsonl" \
  --target-id paroutes-n5-04927 \
  --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
  --manifest "$BASE/model_manifest_ablation_v1.json" \
  --cache-dir "$OUT/cache" \
  --output-dir "$OUT" \
  --device cuda:0 \
  --max-targets 1 \
  --simulations 100 \
  --cpuct 4.0 \
  --heuristic complexity \
  --step-penalty 0.0 \
  --max-expansions 10 \
  --max-expansion-requests 10 \
  --time-limit-seconds 120 \
  --atom-threshold 0.85 \
  --candidates-per-branch 5 \
  --num-beams 5 \
  --seed 42 \
  2>&1 | tee "$OUT/run.log"

echo "MEEA*-style smoke complete: $OUT/summary.json"
