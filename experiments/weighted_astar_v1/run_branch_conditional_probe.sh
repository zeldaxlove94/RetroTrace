#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

export PYTHONPATH="/home/lyq/deepseek/syntheseus-v0.8.0:${PYTHONPATH:-}"
GPU="${GPU:-0}"
OUT="work/weighted_astar_paroutes_n5/branch_conditional_probe_v1"
mkdir -p "$OUT"

python experiments/weighted_astar_v1/smoke_test_branch_balanced.py

CUDA_VISIBLE_DEVICES="$GPU" python -u \
  experiments/weighted_astar_v1/run_syntheseus_retrostar_pilot.py \
  --targets work/weighted_astar_paroutes_n5/dev_targets.jsonl \
  --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
  --manifest work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json \
  --cache-dir work/weighted_astar_paroutes_n5/cache \
  --output-dir "$OUT" \
  --device cuda:0 \
  --target-id paroutes-n5-05032 \
  --target-id paroutes-n5-01899 \
  --model-call-limit 100 \
  --time-limit-seconds 300 \
  --branch-mode dual \
  --probability-mode branch_conditional_max \
  2>&1 | tee "$OUT/pilot.log"
