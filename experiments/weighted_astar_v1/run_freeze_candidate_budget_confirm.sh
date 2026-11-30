#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

P14="work/weighted_astar_paroutes_n5/locked1000_branch_ablation_v1"
P15="work/weighted_astar_paroutes_n5/locked1000_candidate_budget_v1"
OUT="work/weighted_astar_paroutes_n5/candidate_budget_confirm_v1"
mkdir -p "$OUT"

python -u experiments/weighted_astar_v1/locked1000_candidate_budget_confirm_protocol.py freeze \
  --cohort1-targets work/weighted_astar_paroutes_n5/locked_eval_v1/locked_targets.jsonl \
  --cohort1-records 500 \
  --cohort2-targets work/weighted_astar_paroutes_n5/confirmatory500_v1/locked_targets.jsonl \
  --cohort2-records 500 \
  --phase14-manifest "$P14/manifest.json" \
  --phase15-comparison "$P15/comparison.json" \
  --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
  --model-manifest work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json \
  --repo-root . \
  --output-dir "$OUT" \
  --per-cohort 100 \
  | tee "$OUT/freeze.log"
