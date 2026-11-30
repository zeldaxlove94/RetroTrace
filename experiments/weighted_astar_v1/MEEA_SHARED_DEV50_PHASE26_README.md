# MEEA*-style shared-heuristic development-50 audit (Phase 26)

Phase 25 confirmed that the real DGTA path executes 100 look-ahead simulations
per expansion and closes its logical-request accounting. Phase 26 runs the
already frozen 50-target PaRoutes development set. It is an implementation and
feasibility audit, not a final benchmark or a new hyperparameter search.

Frozen settings: DGTA Dual-5+5, generator-score ranking, branch-balanced
probabilities, complexity heuristic, `K_MCTS=100`, `c_puct=4.0`, uniform child
prior, first solution, and `100 logical requests / 300 seconds` per target.
This remains a controlled `MEEA*-style shared-heuristic` adaptation without the
MEEA*-PC learned/path-consistency value model.

## Install

```bash
cd ~/deepseek/DGTA_NG
unzip -o weighted_astar_v1_meea_shared_dev50_phase26.zip -d .
python -m py_compile \
  experiments/weighted_astar_v1/meea_shared_heuristic.py \
  experiments/weighted_astar_v1/run_meea_shared_heuristic_pilot.py \
  experiments/weighted_astar_v1/combine_meea_shared_dev50.py
bash -n experiments/weighted_astar_v1/run_meea_shared_dev50_shard.sh
bash -n experiments/weighted_astar_v1/combine_meea_shared_dev50.sh
```

## Run in parallel

GPU 0:

```bash
GPU=0 SHARD=0 bash experiments/weighted_astar_v1/run_meea_shared_dev50_shard.sh
```

GPU 1:

```bash
GPU=1 SHARD=1 bash experiments/weighted_astar_v1/run_meea_shared_dev50_shard.sh
```

Each GPU receives exactly 25 targets. The hard upper bound is about 2.1 hours
per GPU from the 300-second target limit; actual time may be lower. Runs are
resumable and preserve completed target JSON files.

## Combine after both GPUs finish

```bash
bash experiments/weighted_astar_v1/combine_meea_shared_dev50.sh
```

Return one file:

```text
work/weighted_astar_paroutes_n5/meea_shared_dev50_v1/summary.json
```

The combiner validates both shard identities, all 50 target IDs and order,
asset fingerprints, algorithm parameters, request limits, and per-target
request counts before writing the frozen combined summary.
