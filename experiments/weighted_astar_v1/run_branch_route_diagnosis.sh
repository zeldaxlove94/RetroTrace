#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

OUT="work/weighted_astar_paroutes_n5/branch_route_diagnosis"
mkdir -p "$OUT"

python -u experiments/weighted_astar_v1/diagnose_branch_route.py \
  --target-id paroutes-n5-05032 \
  --cache-dir work/weighted_astar_paroutes_n5/cache \
  --global-summary work/weighted_astar_paroutes_n5/dual50_ablation_v1/summary.json \
  --global-target work/weighted_astar_paroutes_n5/dual50_ablation_v1/targets/paroutes-n5-05032.json \
  --edit-summary work/weighted_astar_paroutes_n5/edit_only50/summary.json \
  --edit-target work/weighted_astar_paroutes_n5/edit_only50/targets/paroutes-n5-05032.json \
  --balanced-summary work/weighted_astar_paroutes_n5/branch_balanced_probe_v1/summary.json \
  --balanced-target work/weighted_astar_paroutes_n5/branch_balanced_probe_v1/targets/paroutes-n5-05032.json \
  --output "$OUT/paroutes-n5-05032.json" \
  2>&1 | tee "$OUT/paroutes-n5-05032.log"
