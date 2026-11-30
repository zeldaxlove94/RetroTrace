# Syntheseus MCTS 50-target development pilot (Phase 22)

This development pilot estimates MCTS route success, actual reaction-model
requests, request-limit overshoot, and runtime before any formal paired
baseline is frozen. It uses all 50 pre-existing PaRoutes development targets;
no locked or reserved target is opened.

Frozen per-target configuration:

- PaRoutes n5 official stock;
- DGTA Dual-5+5 generator-balanced single-step policy;
- Syntheseus v0.8.0 `MolSetMCTS`;
- binary solution reward and constant 0.5 value;
- probability policy temperature 3.0;
- PUCB bound constant 100;
- nominal `100 requests / 300 seconds`.

## Install

```bash
unzip -o weighted_astar_v1_mcts_dev50_phase22.zip -d .
python -m py_compile \
  experiments/weighted_astar_v1/run_syntheseus_mcts_pilot.py \
  experiments/weighted_astar_v1/combine_mcts_dev50.py
bash -n experiments/weighted_astar_v1/run_mcts_dev50_shard.sh
bash -n experiments/weighted_astar_v1/combine_mcts_dev50.sh
```

## Run both shards in parallel

GPU 0:

```bash
GPU=0 SHARD=0 bash experiments/weighted_astar_v1/run_mcts_dev50_shard.sh
```

GPU 1:

```bash
GPU=1 SHARD=1 bash experiments/weighted_astar_v1/run_mcts_dev50_shard.sh
```

Each shard contains exactly 25 targets selected by its zero-based source
position modulo 2. Runs are resumable.

## Combine after both finish

```bash
bash experiments/weighted_astar_v1/combine_mcts_dev50.sh
```

Return this single file:

```text
work/weighted_astar_paroutes_n5/mcts_dev50_v1/summary.json
```

This remains development evidence. Its only decision is whether MCTS is
competitive enough and affordable enough to justify a new frozen 500-target
paired comparison.
