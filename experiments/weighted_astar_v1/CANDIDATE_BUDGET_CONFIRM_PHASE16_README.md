# Candidate-budget confirmatory subset (Phase 16)

Phase 16 selects a second, disjoint 200-target subset from the same completed
Locked-1000 cohorts. The selection excludes every Phase-15 target and uses a new
fixed SHA-256 salt without reading outcomes.

It repeats Product-10 and Edit-10 with the same Weighted A* configuration and
reuses frozen Dual-5+5 outcomes. The final command reports both the new 200-target
result and a combined 400-target comparison.

## Freeze

```bash
bash -n experiments/weighted_astar_v1/run_freeze_candidate_budget_confirm.sh
bash -n experiments/weighted_astar_v1/run_candidate_budget_confirm.sh
bash -n experiments/weighted_astar_v1/combine_candidate_budget_confirm.sh
python -m py_compile experiments/weighted_astar_v1/locked1000_candidate_budget_confirm_protocol.py
bash experiments/weighted_astar_v1/run_freeze_candidate_budget_confirm.sh
```

## Run in parallel

```bash
GPU=0 MODE=product bash experiments/weighted_astar_v1/run_candidate_budget_confirm.sh
```

```bash
GPU=1 MODE=edit bash experiments/weighted_astar_v1/run_candidate_budget_confirm.sh
```

## Combine

```bash
bash experiments/weighted_astar_v1/combine_candidate_budget_confirm.sh
```

Upload the combined authoritative result:

```text
work/weighted_astar_paroutes_n5/candidate_budget_confirm_v1/comparison_400.json
```
