#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

OUT="work/weighted_astar_paroutes_n5/locked1000_overlap_analysis_v1"
mkdir -p "$OUT"

python -u experiments/weighted_astar_v1/analyze_locked1000_overlap.py \
  --comparison work/weighted_astar_paroutes_n5/locked_eval_v1/direct_retrostar_baseline/comparison.json \
  --comparison work/weighted_astar_paroutes_n5/confirmatory500_v1/direct_retrostar_baseline/comparison.json \
  --targets /home/lyq/deepseek/PaRoutes-main/data/n5-targets.txt \
  --closed-input-dir work/ord_retro_50k_closed_v2_model_inputs \
  --candidate-dir work/ord_retro_50k_candidate_v1 \
  --output "$OUT/summary.json" \
  2>&1 | tee "$OUT/analysis.log"
