# MCTS first-solution protocol check (Phase 23)

Phase 22 used the public tutorial default `stop_on_first_solution=false`. It
therefore continued MCTS after a stock-connected route had already been found,
while the frozen Weighted A* and Retro*-0 route-finding comparisons stop at the
first solution. Phase 23 corrects only this termination mismatch.

Everything else remains fixed: the same 50 development targets, PaRoutes n5
stock, DGTA Dual-5+5 generator-balanced policy, MCTS hyperparameters, seed, and
`100 requests / 300 seconds` limits. This is a protocol correction rather than
a model or search-policy tuning step.

## Install

```bash
unzip -o weighted_astar_v1_mcts_first_solution_phase23.zip -d .
python -m py_compile \
  experiments/weighted_astar_v1/run_syntheseus_mcts_pilot.py \
  experiments/weighted_astar_v1/combine_mcts_dev50.py
bash -n experiments/weighted_astar_v1/run_mcts_dev50_first_solution_shard.sh
bash -n experiments/weighted_astar_v1/combine_mcts_dev50_first_solution.sh
```

## Run in parallel

GPU 0:

```bash
GPU=0 SHARD=0 bash experiments/weighted_astar_v1/run_mcts_dev50_first_solution_shard.sh
```

GPU 1:

```bash
GPU=1 SHARD=1 bash experiments/weighted_astar_v1/run_mcts_dev50_first_solution_shard.sh
```

## Combine

```bash
bash experiments/weighted_astar_v1/combine_mcts_dev50_first_solution.sh
```

Return:

```text
work/weighted_astar_paroutes_n5/mcts_dev50_first_solution_v1/summary.json
```
