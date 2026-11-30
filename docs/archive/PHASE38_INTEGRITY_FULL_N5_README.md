# Phase 38: integrity-corrected PaRoutes n5 full evaluation

## Purpose

Phase 38 applies the frozen Phase-36 Weighted A* configuration and the same
heavy-element atom-source filter to all 10,000 PaRoutes n5 targets. No parameter
is selected from Phase-37 outcomes. The previous 84.0% Stage-1 result is retained
only as unfiltered audit history and is not reused as a submission result.

The run uses 12 deterministic shards. Each new shard reads only raw branch
candidates from its corresponding frozen Phase-32 cache (`shard % 4`); ranked
legacy actions are never reused. Filtering, probability renormalization, action
ranking, and search are rebuilt in a new cache namespace.

## Install and preflight

```bash
cd ~/deepseek/DGTA_NG
sha256sum weighted_astar_v1_phase38_integrity_full_n5_v1.zip
unzip -o weighted_astar_v1_phase38_integrity_full_n5_v1.zip -d .

python -m py_compile \
  experiments/weighted_astar_v1/prepare_phase38_integrity_full_n5.py \
  experiments/weighted_astar_v1/combine_phase38_integrity_full_n5.py \
  experiments/weighted_astar_v1/smoke_test_phase38_integrity_full_n5.py

python experiments/weighted_astar_v1/smoke_test_phase38_integrity_full_n5.py

for script in \
  experiments/weighted_astar_v1/run_freeze_phase38_integrity_full_n5.sh \
  experiments/weighted_astar_v1/run_phase38_integrity_full_n5_shard.sh \
  experiments/weighted_astar_v1/run_phase38_integrity_full_n5_gpu.sh \
  experiments/weighted_astar_v1/combine_phase38_integrity_full_n5.sh; do
  bash -n "$script"
done
```

The smoke test must report `status: PASS`; every shell syntax check must exit
silently.

## Freeze

```bash
bash experiments/weighted_astar_v1/run_freeze_phase38_integrity_full_n5.sh
```

The command verifies the 10,000-target JSONL, stock, model manifest, all four
legacy Stage-1 summaries, and the existence of every raw cache before writing
the Phase-38 freeze manifest.

## Run on one free A800

Use GPU 0 and exactly three processes at a time. The chained command is
resumable and starts the next batch only after the current three shards finish.

```bash
GPU=0 NUM_SHARDS=12 SHARDS="0 1 2" bash \
  experiments/weighted_astar_v1/run_phase38_integrity_full_n5_gpu.sh && \
GPU=0 NUM_SHARDS=12 SHARDS="3 4 5" bash \
  experiments/weighted_astar_v1/run_phase38_integrity_full_n5_gpu.sh && \
GPU=0 NUM_SHARDS=12 SHARDS="6 7 8" bash \
  experiments/weighted_astar_v1/run_phase38_integrity_full_n5_gpu.sh && \
GPU=0 NUM_SHARDS=12 SHARDS="9 10 11" bash \
  experiments/weighted_astar_v1/run_phase38_integrity_full_n5_gpu.sh && \
bash experiments/weighted_astar_v1/combine_phase38_integrity_full_n5.sh
```

Run the chain inside `tmux`. If interrupted, execute the same command again;
atomic per-target records are resumed after run-fingerprint validation.

## Outputs

```text
work/weighted_astar_paroutes_n5/full_n5_final_v1/
  phase38_integrity_full_n5_v1/
    freeze_manifest.json
    stage1/
    cache/
    summary.json
    per_target.jsonl
```

The strict combiner rejects incomplete shards, target-order changes, duplicate
targets, changed budgets, changed hashes, incorrect legacy-cache mapping, or
reuse of legacy ranked actions. Only after Stage 1 is combined may its failures
be frozen for the already fixed two-stage fallback policy.
