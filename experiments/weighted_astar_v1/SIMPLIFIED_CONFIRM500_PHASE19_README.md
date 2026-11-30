# Simplified-policy independent Confirmatory-500 (Phase 19)

Phase 19 evaluates a configuration chosen after Phase 18 on 500 PaRoutes
targets whose outcomes have never been inspected. The targets are parent
locked-list source positions 1000 through 1499; positions 0 through 999 were
used by the two earlier Locked-500 cohorts.

The paired comparison uses identical Dual-5+5 candidates and Weighted A*
budgets:

- original: learned Reranker + global softmax;
- simplified: generator scores + branch-balanced normalization.

## Freeze

```bash
bash -n experiments/weighted_astar_v1/run_freeze_simplified_confirm500.sh
bash -n experiments/weighted_astar_v1/run_simplified_confirm500.sh
bash -n experiments/weighted_astar_v1/compare_simplified_confirm500.sh
python -m py_compile \
  experiments/weighted_astar_v1/simplified_policy_confirm_protocol.py
bash experiments/weighted_astar_v1/run_freeze_simplified_confirm500.sh
```

## Run in parallel

```bash
GPU=0 MODE=original bash experiments/weighted_astar_v1/run_simplified_confirm500.sh
```

```bash
GPU=1 MODE=simplified bash experiments/weighted_astar_v1/run_simplified_confirm500.sh
```

## Compare

```bash
bash experiments/weighted_astar_v1/compare_simplified_confirm500.sh
```

Upload:

```text
work/weighted_astar_paroutes_n5/simplified_confirm500_v1/comparison.json
```
