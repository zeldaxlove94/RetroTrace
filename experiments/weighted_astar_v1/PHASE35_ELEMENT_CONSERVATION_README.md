# Phase 35A: heavy-element conservation gate

The deterministic case selection revealed success-labelled reaction actions
whose product contains heavy atoms absent from the complete precursor set. This
CPU-only audit therefore scans every frozen Stage-1 successful route on
PaRoutes n5 and ChEMBL-1000 before Figure 4 is drawn.

The necessary rule is:

> For each non-hydrogen element in each action, the sum across all precursors
> must be at least the product count.

A failure is a definite atom-source impossibility for the recorded precursor
set. A pass is not proof of reaction validity or experimental feasibility.

## Run

```bash
cd ~/deepseek/DGTA_NG
unzip -o weighted_astar_v1_phase35a_element_conservation.zip -d .

python -m py_compile \
  experiments/weighted_astar_v1/audit_phase35_element_conservation.py \
  experiments/weighted_astar_v1/smoke_test_phase35_element_conservation.py

python experiments/weighted_astar_v1/smoke_test_phase35_element_conservation.py
time bash experiments/weighted_astar_v1/run_phase35_element_conservation.sh
```

No GPU or model loading is required. Return:

```text
work/weighted_astar_case_study_v1/element_conservation_v1/summary.json
work/weighted_astar_case_study_v1/element_conservation_v1/audit.log
```

The large per-target JSONL is only needed if the summary reveals a substantial
violation rate or if target-level follow-up is required.
