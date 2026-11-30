# Locked-1000 matched-candidate control (Phase 15)

Phase 14 compared Dual-5+5 against Product-5 and Edit-5. This post-hoc control
reuses exactly the same 200 targets and compares Dual-5+5 with Product-10 and
Edit-10. Each mode can therefore generate up to 10 candidate sequences per
expansion.

The generated-sequence count is matched, although adapter-switch overhead and
generated token lengths can still differ.

## Freeze

```bash
bash -n experiments/weighted_astar_v1/run_freeze_locked1000_candidate_budget.sh
bash -n experiments/weighted_astar_v1/run_locked1000_candidate_budget.sh
bash -n experiments/weighted_astar_v1/combine_locked1000_candidate_budget.sh
python -m py_compile experiments/weighted_astar_v1/locked1000_candidate_budget_protocol.py
bash experiments/weighted_astar_v1/run_freeze_locked1000_candidate_budget.sh
```

## Run in parallel

GPU 0:

```bash
GPU=0 MODE=product bash experiments/weighted_astar_v1/run_locked1000_candidate_budget.sh
```

GPU 1:

```bash
GPU=1 MODE=edit bash experiments/weighted_astar_v1/run_locked1000_candidate_budget.sh
```

## Combine

```bash
bash experiments/weighted_astar_v1/combine_locked1000_candidate_budget.sh
```

Authoritative output:

```text
work/weighted_astar_paroutes_n5/locked1000_candidate_budget_v1/comparison.json
```
