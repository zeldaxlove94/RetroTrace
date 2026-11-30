# Confirmatory-500 resource and failure audit (Phase 29)

This phase reads the existing frozen Confirmatory-500 outputs. It does not run
DGTA, any search algorithm, or a GPU job.

It reports:

- exact termination counts for Weighted A* and MEEA*-style;
- observed request/time boundary classes for MCTS, whose frozen summary has no
  explicit termination enum;
- Stage-1/2/3 contributions and final failures for the cascade;
- request and historical elapsed-time distributions;
- observed success attainment at 10/25/50/75/100/150/200/300 logical requests;
- bootstrap intervals for mean requests and paired request differences;
- the additional requests required for each success recovered by the cascade.

The request curve describes when solutions appeared in the frozen runs. It is
not a counterfactual rerun at every budget. Historical elapsed times include
persistent-cache and machine-load effects and are not presented as a fair
cold-cache wall-clock comparison. Cascade elapsed time is not stored in the
logical comparison and is not imputed.

Run:

```bash
cd ~/deepseek/DGTA_NG
python -m py_compile \
  experiments/weighted_astar_v1/analyze_confirm500_resources.py \
  experiments/weighted_astar_v1/smoke_test_confirm500_resources.py
python experiments/weighted_astar_v1/smoke_test_confirm500_resources.py
bash -n experiments/weighted_astar_v1/run_confirm500_resources.sh
bash experiments/weighted_astar_v1/run_confirm500_resources.sh
```

Return:

```text
work/weighted_astar_paroutes_n5/simplified_confirm500_v1/resource_failure_audit_v1/summary.json
```
