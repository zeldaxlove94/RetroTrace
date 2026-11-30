#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
# No GPU is requested; model/search libraries are not imported.
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
OUTPUT="${PHASE42_OUTPUT:-work/weighted_astar_route_analysis_v1/phase42_existing_routes_v1}"
mkdir -p "$(dirname "$OUTPUT")"
exec 8>"${OUTPUT}.lock"
flock -n 8 || { echo "Phase 42 is already running for this output" >&2; exit 3; }
python -u experiments/weighted_astar_v1/smoke_test_phase42_existing_routes.py
python -u experiments/weighted_astar_v1/analyze_phase42_existing_routes.py \
  --repo-root "$ROOT" \
  --paroutes-stock "${PAROUTES_STOCK:-/home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt}" \
  --chembl-stock "${CHEMBL_STOCK:-work/weighted_astar_chembl1000_v1/assets/origin_dict.csv}" \
  --output-dir "$OUTPUT" 2>&1 | tee "${OUTPUT}.log"
sha256sum "$OUTPUT/summary.json" "$OUTPUT/case_selection.json" "$OUTPUT/case_routes.json"
echo "Phase 42 finished. Return summary.json, case_selection.json, case_routes.json and analysis_report.md."
