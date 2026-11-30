# Phase 35: deterministic case-study selection

This phase selects Figure-4 cases from frozen PaRoutes n5 and ChEMBL-1000
outputs. It performs no model inference and requires no GPU.

The three panels are:

- A: a PaRoutes Stage-1 success with complementary generator sources;
- B: a ChEMBL training-non-overlap success;
- C: a final PaRoutes failure boundary with a non-empty partial route.

Selection follows `paper/DGTA_CASE_STUDY_PLAN.md`: eligibility filters are
applied first, then candidates are ordered by a fixed-salt SHA-256 digest. The
first five candidates are retained for audit. Visual appearance cannot change
the selected primary case.

## Install and preflight

```bash
cd ~/deepseek/DGTA_NG
unzip -o weighted_astar_v1_phase35_case_selection.zip -d .

python -m py_compile \
  experiments/weighted_astar_v1/select_phase35_case_studies.py \
  experiments/weighted_astar_v1/smoke_test_phase35_case_selection.py

python experiments/weighted_astar_v1/smoke_test_phase35_case_selection.py

bash -n experiments/weighted_astar_v1/run_phase35_case_selection.sh
```

## Run

```bash
time bash experiments/weighted_astar_v1/run_phase35_case_selection.sh
```

The run reads 11,000 target-level JSON files and streams the 23.08-million-row
ChEMBL stock once to verify only the displayed stock leaves. Expected runtime
is minutes rather than hours and host memory use is modest.

## Return these files

```text
work/weighted_astar_case_study_v1/case_selection.json
work/weighted_astar_case_study_v1/case_routes.json
work/weighted_astar_case_study_v1/case_study_audit.md
work/weighted_astar_case_study_v1/select.log
```

Do not manually substitute another target after seeing molecule drawings. If a
selected route has a serious chemical anomaly, retain the primary selection in
the audit and inspect the already frozen next candidate.
