#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
mkdir -p work/weighted_astar_case_study_v1

python -u experiments/weighted_astar_v1/select_phase35_case_studies.py \
  --paroutes-stage1-summary work/weighted_astar_paroutes_n5/full_n5_final_v1/stage1_summary.json \
  --paroutes-stage1-per-target work/weighted_astar_paroutes_n5/full_n5_final_v1/stage1_per_target.jsonl \
  --paroutes-stage1-dir work/weighted_astar_paroutes_n5/full_n5_final_v1/stage1 \
  --paroutes-phase33-summary work/weighted_astar_paroutes_n5/full_n5_final_v1/phase33_fallback_v1/summary.json \
  --paroutes-phase33-per-target work/weighted_astar_paroutes_n5/full_n5_final_v1/phase33_fallback_v1/per_target.jsonl \
  --chembl-summary work/weighted_astar_chembl1000_v1/full1000_summary.json \
  --chembl-per-target work/weighted_astar_chembl1000_v1/full1000_per_target.jsonl \
  --chembl-stage1-dir work/weighted_astar_chembl1000_v1/full1000/stage1 \
  --paroutes-stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
  --chembl-stock-csv work/weighted_astar_chembl1000_v1/assets/origin_dict.csv \
  --output-dir work/weighted_astar_case_study_v1 \
  | tee work/weighted_astar_case_study_v1/select.log

sha256sum \
  work/weighted_astar_case_study_v1/case_selection.json \
  work/weighted_astar_case_study_v1/case_routes.json \
  work/weighted_astar_case_study_v1/case_study_audit.md
