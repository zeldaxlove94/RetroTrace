# Learned-reranker contribution ablation (Phase 17)

Phase 17 deterministically selects a new 200-target subset after excluding all
400 targets used in Phases 15 and 16. Selection uses a fixed SHA-256 salt and
does not read target outcomes.

The primary comparison holds the Dual-5+5 candidate set, branch-balanced
normalization, and Weighted A* budget fixed:

- `learned_balanced`: learned candidate Reranker scores;
- `generator_balanced`: no learned Reranker is loaded; branch-local generator
  sequence scores are softmax-normalized and mixed with equal branch mass.

Frozen learned-Reranker/global-softmax Stage-1 outcomes are included only as a
contextual reference.

## Freeze

```bash
bash -n experiments/weighted_astar_v1/run_freeze_reranker_ablation.sh
bash -n experiments/weighted_astar_v1/run_reranker_ablation.sh
bash -n experiments/weighted_astar_v1/compare_reranker_ablation.sh
python -m py_compile experiments/weighted_astar_v1/ranking_policies.py \
  experiments/weighted_astar_v1/single_step_expander.py \
  experiments/weighted_astar_v1/run_weighted_astar_pilot.py \
  experiments/weighted_astar_v1/locked1000_reranker_ablation_protocol.py
bash experiments/weighted_astar_v1/run_freeze_reranker_ablation.sh
```

## Run in parallel

```bash
GPU=0 MODE=learned bash experiments/weighted_astar_v1/run_reranker_ablation.sh
```

```bash
GPU=1 MODE=generator bash experiments/weighted_astar_v1/run_reranker_ablation.sh
```

## Compare

```bash
bash experiments/weighted_astar_v1/compare_reranker_ablation.sh
```

Upload:

```text
work/weighted_astar_paroutes_n5/reranker_ablation_v1/comparison.json
```
