#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

OUT="work/weighted_astar_paroutes_n5/weighted_global_conditional_cascade.json"

python -u experiments/weighted_astar_v1/summarize_search_cascade.py \
  --weighted-summary work/weighted_astar_paroutes_n5/weighted_astar_global_w15_full50_v1/summary.json \
  --weighted-target-dir work/weighted_astar_paroutes_n5/weighted_astar_global_w15_full50_v1/targets \
  --global-summary work/weighted_astar_paroutes_n5/dual50_ablation_v1/summary.json \
  --global-target-dir work/weighted_astar_paroutes_n5/dual50_ablation_v1/targets \
  --conditional-summary work/weighted_astar_paroutes_n5/branch_conditional50_v1/summary.json \
  --conditional-target-dir work/weighted_astar_paroutes_n5/branch_conditional50_v1/targets \
  --overlap-audit work/weighted_astar_paroutes_n5/training_overlap_audit.json \
  --output "$OUT" \
  2>&1 | tee work/weighted_astar_paroutes_n5/weighted_global_conditional_cascade.log
