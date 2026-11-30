# Fixed Confirmatory-500 MCTS baseline (Phase 24)

This phase adds a paired public search baseline to the already frozen Phase 19
target cohort. It does not select new targets or modify the proposed method.

The 500 targets are exactly
`work/weighted_astar_paroutes_n5/simplified_confirm500_v1/targets.jsonl`.
Existing results on these targets are:

- simplified generator-balanced Weighted A* Stage 1: 398/500 (79.6%);
- simplified three-stage cascade: 444/500 (88.8%).

MCTS was configured only on the separate 50-target development set. Its final
configuration is frozen before reading any MCTS outcomes on these 500 targets:
DGTA Dual-5+5 generator-balanced candidates, MolSetMCTS, binary stock reward,
constant value 0.5, probability temperature 3.0, PUCB constant 100, first-route
stopping, and `100 requests / 300 seconds` per target.

This is a retrospective paired baseline on a pre-existing fixed cohort. It
must not be described as a newly selected prospective confirmatory cohort.

## Install

```bash
unzip -o weighted_astar_v1_mcts_confirm500_phase24.zip -d .
python -m py_compile \
  experiments/weighted_astar_v1/run_syntheseus_mcts_pilot.py \
  experiments/weighted_astar_v1/combine_mcts_dev50.py
bash -n experiments/weighted_astar_v1/run_mcts_simplified_confirm500_shard.sh
bash -n experiments/weighted_astar_v1/combine_mcts_simplified_confirm500.sh
```

## Run two 250-target shards in parallel

GPU 0:

```bash
GPU=0 SHARD=0 bash experiments/weighted_astar_v1/run_mcts_simplified_confirm500_shard.sh
```

GPU 1:

```bash
GPU=1 SHARD=1 bash experiments/weighted_astar_v1/run_mcts_simplified_confirm500_shard.sh
```

The runner is resumable. Based on Phase 23, expect roughly 6.5--8 hours wall
time with both GPUs, depending on contention and timeout frequency.

## Combine

```bash
bash experiments/weighted_astar_v1/combine_mcts_simplified_confirm500.sh
```

Return:

```text
work/weighted_astar_paroutes_n5/simplified_confirm500_v1/mcts_first_solution_v1/summary.json
```
