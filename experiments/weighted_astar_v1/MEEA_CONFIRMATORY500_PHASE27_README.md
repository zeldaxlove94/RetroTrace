# Fixed Confirmatory-500 MEEA*-style baseline (Phase 27)

Phase 26 found 43/50 routes for MEEA*-style shared-heuristic, equal to the
existing simplified Weighted A* development success count but using 1,413
versus 1,251 logical requests. The implementation and budget accounting are
stable, so Phase 27 performs one frozen retrospective paired comparison on the
pre-existing Phase-19 Confirmatory-500 cohort.

No parameter is selected from these 500 outcomes. The method remains the
controlled `MEEA*-style shared-heuristic` adaptation, not MEEA*-PC. It uses the
same DGTA Dual-5+5 generator-balanced one-step policy, PaRoutes stock, targets,
and `100 logical requests / 300 seconds` budget as simplified Weighted A*,
first-solution MCTS, and the Stage-1 component of the frozen cascade.

## Install

```bash
cd ~/deepseek/DGTA_NG
unzip -o weighted_astar_v1_meea_confirm500_phase27.zip -d .
python -m py_compile \
  experiments/weighted_astar_v1/meea_shared_heuristic.py \
  experiments/weighted_astar_v1/run_meea_shared_heuristic_pilot.py \
  experiments/weighted_astar_v1/combine_meea_shared_dev50.py \
  experiments/weighted_astar_v1/compare_meea_confirm500.py
bash -n experiments/weighted_astar_v1/run_meea_confirm500_shard.sh
bash -n experiments/weighted_astar_v1/combine_meea_confirm500.sh
bash -n experiments/weighted_astar_v1/compare_meea_confirm500.sh
```

## Run two 250-target shards in parallel

GPU 0:

```bash
GPU=0 SHARD=0 bash experiments/weighted_astar_v1/run_meea_confirm500_shard.sh
```

GPU 1:

```bash
GPU=1 SHARD=1 bash experiments/weighted_astar_v1/run_meea_confirm500_shard.sh
```

The observed development mean extrapolates to roughly 4 hours per GPU. Allow
4--10 hours for the harder cohort and contention; the strict timeout-only
upper bound is 20.8 hours per GPU. Runs are resumable.

## Combine and compare

```bash
bash experiments/weighted_astar_v1/combine_meea_confirm500.sh
bash experiments/weighted_astar_v1/compare_meea_confirm500.sh
```

Return both files:

```text
work/weighted_astar_paroutes_n5/simplified_confirm500_v1/meea_shared_v1/summary.json
work/weighted_astar_paroutes_n5/simplified_confirm500_v1/meea_shared_v1/paired_comparison.json
```

The second file reports Wilson intervals and exact paired McNemar tests against
first-solution MCTS, simplified Weighted A* Stage 1, and the complete frozen
three-stage cascade.
