# Phase 36: integrity-corrected search baselines

## Purpose

Rerun the three controlled search baselines on the fixed Confirmatory-500
cohort with the same Phase-36 heavy-element atom-source filter used by Weighted
A*. Historical runner files remain unchanged and are checked against frozen
SHA-256 values before any GPU search begins.

Run one method at a time, in this order: `meea`, `retrostar`, then `mcts`.
Each method uses six deterministic shards, with three processes on each A800.
Do not launch all three methods together.

## Install and CPU checks

```bash
cd ~/deepseek/DGTA_NG
unzip -o weighted_astar_v1_phase36_filtered_baselines_v1.zip -d .

python -m py_compile \
  experiments/weighted_astar_v1/run_integrity_search_wrapper.py \
  experiments/weighted_astar_v1/combine_phase36_integrity_baseline.py \
  experiments/weighted_astar_v1/compare_phase36_integrity_searches.py \
  experiments/weighted_astar_v1/smoke_test_phase36_integrity_baselines.py

python experiments/weighted_astar_v1/smoke_test_phase36_integrity_baselines.py

for script in \
  experiments/weighted_astar_v1/run_phase36_integrity_baseline_shard.sh \
  experiments/weighted_astar_v1/run_phase36_integrity_baseline_gpu.sh \
  experiments/weighted_astar_v1/combine_phase36_integrity_baseline.sh \
  experiments/weighted_astar_v1/compare_phase36_integrity_searches.sh; do
  bash -n "$script"
done
```

The smoke test must print `status: PASS`, and `bash -n` must exit silently,
before GPU launch.

## Launch MEEA first

In the GPU-0 tmux session:

```bash
cd ~/deepseek/DGTA_NG
METHOD=meea GPU=0 NUM_SHARDS=6 SHARDS="0 2 4" bash \
  experiments/weighted_astar_v1/run_phase36_integrity_baseline_gpu.sh
```

In the GPU-1 tmux session:

```bash
cd ~/deepseek/DGTA_NG
METHOD=meea GPU=1 NUM_SHARDS=6 SHARDS="1 3 5" bash \
  experiments/weighted_astar_v1/run_phase36_integrity_baseline_gpu.sh
```

After both commands finish:

```bash
METHOD=meea NUM_SHARDS=6 bash \
  experiments/weighted_astar_v1/combine_phase36_integrity_baseline.sh
```

## Remaining methods

Repeat the same three commands with `METHOD=retrostar`, then with
`METHOD=mcts`. Do not add `--overwrite`: interrupted shards resume from their
per-target records.

After all three combined summaries exist:

```bash
bash experiments/weighted_astar_v1/compare_phase36_integrity_searches.sh
```

## Output locations

```text
work/weighted_astar_paroutes_n5/simplified_confirm500_v1/
  phase36_integrity_v1_6shards/
    baselines/
      meea/summary.json
      retrostar/summary.json
      mcts/summary.json
      paired_comparison.json
```

The paired comparison is submission-eligible only after all four methods use
the same fixed target cohort, stock, DGTA action policy, necessary
heavy-element filter, nominal search budget, and seed. Elapsed time is
descriptive because the filtered persistent caches are reused; logical request
counts remain the primary resource metric.
