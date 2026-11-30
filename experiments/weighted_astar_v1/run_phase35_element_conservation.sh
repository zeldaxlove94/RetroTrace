#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
mkdir -p work/weighted_astar_case_study_v1/element_conservation_v1

python -u experiments/weighted_astar_v1/audit_phase35_element_conservation.py \
  --paroutes-summary work/weighted_astar_paroutes_n5/full_n5_final_v1/stage1_summary.json \
  --paroutes-per-target work/weighted_astar_paroutes_n5/full_n5_final_v1/stage1_per_target.jsonl \
  --paroutes-stage1-dir work/weighted_astar_paroutes_n5/full_n5_final_v1/stage1 \
  --chembl-summary work/weighted_astar_chembl1000_v1/full1000_summary.json \
  --chembl-per-target work/weighted_astar_chembl1000_v1/full1000_per_target.jsonl \
  --chembl-stage1-dir work/weighted_astar_chembl1000_v1/full1000/stage1 \
  --case-selection work/weighted_astar_case_study_v1/case_selection.json \
  --output-dir work/weighted_astar_case_study_v1/element_conservation_v1 \
  | tee work/weighted_astar_case_study_v1/element_conservation_v1/audit.log

sha256sum \
  work/weighted_astar_case_study_v1/element_conservation_v1/summary.json \
  work/weighted_astar_case_study_v1/element_conservation_v1/per_target.jsonl
