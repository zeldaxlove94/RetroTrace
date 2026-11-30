# Remaining-400 reranker confirmation (Phase 18)

Phase 18 uses every target remaining after subtracting the disjoint 400-target
candidate-budget study and the Phase-17 200-target reranker study from the
Locked-1000 cohorts. This leaves exactly 200 targets per cohort and requires no
ranking or sampling.

As in Phase 17, the primary controlled comparison is:

- learned Reranker + branch-balanced normalization;
- generator sequence score + the same branch-balanced normalization.

## Freeze

```bash
bash -n experiments/weighted_astar_v1/run_freeze_reranker_confirm.sh
bash -n experiments/weighted_astar_v1/run_reranker_confirm.sh
bash -n experiments/weighted_astar_v1/compare_reranker_confirm.sh
python -m py_compile \
  experiments/weighted_astar_v1/locked1000_reranker_confirm_protocol.py
bash experiments/weighted_astar_v1/run_freeze_reranker_confirm.sh
```

## Run in parallel

```bash
GPU=0 MODE=learned bash experiments/weighted_astar_v1/run_reranker_confirm.sh
```

```bash
GPU=1 MODE=generator bash experiments/weighted_astar_v1/run_reranker_confirm.sh
```

## Compare and combine

```bash
bash experiments/weighted_astar_v1/compare_reranker_confirm.sh
```

Upload the combined result:

```text
work/weighted_astar_paroutes_n5/reranker_confirm_v1/comparison_600.json
```
