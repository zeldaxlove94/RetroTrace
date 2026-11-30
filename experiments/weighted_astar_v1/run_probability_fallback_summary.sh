#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

OUT="work/weighted_astar_paroutes_n5/global_to_branch_conditional_fallback.json"

python -u experiments/weighted_astar_v1/summarize_probability_fallback.py \
  --primary-summary work/weighted_astar_paroutes_n5/dual50_ablation_v1/summary.json \
  --fallback-summary work/weighted_astar_paroutes_n5/branch_conditional50_v1/summary.json \
  --fallback-target-dir work/weighted_astar_paroutes_n5/branch_conditional50_v1/targets \
  --overlap-audit work/weighted_astar_paroutes_n5/training_overlap_audit.json \
  --output "$OUT" \
  2>&1 | tee work/weighted_astar_paroutes_n5/global_to_branch_conditional_fallback.log
