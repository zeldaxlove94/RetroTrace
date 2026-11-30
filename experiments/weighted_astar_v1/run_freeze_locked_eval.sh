#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

OUT="work/weighted_astar_paroutes_n5/locked_eval_v1"
mkdir -p "$OUT"

python -u experiments/weighted_astar_v1/freeze_paroutes_locked_eval.py \
  --targets /home/lyq/deepseek/PaRoutes-main/data/n5-targets.txt \
  --development-targets work/weighted_astar_paroutes_n5/dev_targets.jsonl \
  --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
  --model-manifest work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json \
  --repo-root . \
  --output-dir "$OUT" \
  --syntheseus-commit 13cc04beae89293253c1f413a043816f2a8d7a1d \
  --paroutes-commit bc5e69568092246f7c7bb5405216f8a3a334adbc \
  2>&1 | tee "$OUT/freeze.log"
