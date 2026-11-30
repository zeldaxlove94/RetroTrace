#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:-0}"
OUT="work/weighted_astar_paroutes_n5/weighted_astar_global_w15_pilot10_v1"
mkdir -p "$OUT"

python experiments/weighted_astar_v1/smoke_test_core.py

CUDA_VISIBLE_DEVICES="$GPU" python -u \
  experiments/weighted_astar_v1/run_weighted_astar_pilot.py \
  --targets work/weighted_astar_paroutes_n5/dev_targets.jsonl \
  --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
  --manifest work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json \
  --cache-dir work/weighted_astar_paroutes_n5/cache_weighted_astar_global_w15_v1 \
  --output-dir "$OUT" \
  --device cuda:0 \
  --max-targets 10 \
  --weight 1.5 \
  --heuristic complexity \
  --step-penalty 0 \
  --max-expansions 100 \
  --max-expansion-requests 100 \
  --max-depth 0 \
  --time-limit-seconds 300 \
  --branch-mode dual \
  --probability-mode global_softmax \
  2>&1 | tee "$OUT/pilot.log"
