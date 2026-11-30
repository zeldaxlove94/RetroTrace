#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

P14="work/weighted_astar_paroutes_n5/locked1000_branch_ablation_v1"
OUT="work/weighted_astar_paroutes_n5/locked1000_candidate_budget_v1"
mkdir -p "$OUT"

python -u experiments/weighted_astar_v1/locked1000_candidate_budget_protocol.py freeze \
  --phase14-manifest "$P14/manifest.json" \
  --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
  --model-manifest work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json \
  --repo-root . \
  --output-dir "$OUT" \
  | tee "$OUT/freeze.log"
