# Phase 39: integrity-corrected full-n5 fallback

## Purpose

Phase 39 applies the already frozen Phase-37 fallback policy to exactly the
3,149 failures of Phase-38 integrity-corrected PaRoutes n5 Stage 1:

1. learned-reranker Global Retro*-0;
2. learned-reranker branch-conditional Retro*-0 only on Stage-2 failures.

Both stages use the same necessary heavy-element atom-source filter, 100 logical
model calls, 300 seconds, and seed 42. No parameter is selected from Phase-38
outcomes. The cascade is an additional-budget coverage result, not a same-budget
replacement for the single-stage search comparison.

## Cache policy

The freeze step constructs a read-only union of available Phase-33 raw candidate
caches. Duplicate entries must be byte-identical. Historical ranked actions are
never reused: every candidate is filtered, renormalized, and reranked in the new
integrity namespace. Missing historical entries are generated normally, so cache
availability affects runtime only.

## Install and preflight

```bash
cd ~/deepseek/DGTA_NG
sha256sum weighted_astar_v1_phase39_integrity_full_n5_fallback_v1.zip
unzip -o weighted_astar_v1_phase39_integrity_full_n5_fallback_v1.zip -d .

python -m py_compile \
  experiments/weighted_astar_v1/prepare_phase39_legacy_cache_union.py \
  experiments/weighted_astar_v1/run_phase39_integrity_fallback_wrapper.py \
  experiments/weighted_astar_v1/phase39_integrity_full_n5_fallback_protocol.py \
  experiments/weighted_astar_v1/smoke_test_phase39_integrity_full_n5_fallback.py

python experiments/weighted_astar_v1/smoke_test_phase39_integrity_full_n5_fallback.py

for script in \
  experiments/weighted_astar_v1/run_freeze_phase39_integrity_full_n5_fallback.sh \
  experiments/weighted_astar_v1/run_phase39_integrity_full_n5_fallback_shard.sh \
  experiments/weighted_astar_v1/run_phase39_integrity_full_n5_fallback_gpu.sh \
  experiments/weighted_astar_v1/combine_phase39_integrity_full_n5_fallback.sh; do
  bash -n "$script"
done
```

The smoke test must report eight `PASS` checks and all shell syntax checks must
exit silently.

## Freeze failures and raw-cache union

```bash
bash experiments/weighted_astar_v1/run_freeze_phase39_integrity_full_n5_fallback.sh
```

The freeze output must report 10,000 records, 6,851 Stage-1 successes, 3,149
failures, 12 shards, and `fallback_tuning_after_selection: false`.

## Run on one free A800

Run exactly three processes at a time inside `tmux`. The next batch starts only
after the current batch finishes successfully. Per-target records and filtered
caches are resumable.

```bash
GPU=0 NUM_SHARDS=12 SHARDS="0 1 2" bash \
  experiments/weighted_astar_v1/run_phase39_integrity_full_n5_fallback_gpu.sh && \
GPU=0 NUM_SHARDS=12 SHARDS="3 4 5" bash \
  experiments/weighted_astar_v1/run_phase39_integrity_full_n5_fallback_gpu.sh && \
GPU=0 NUM_SHARDS=12 SHARDS="6 7 8" bash \
  experiments/weighted_astar_v1/run_phase39_integrity_full_n5_fallback_gpu.sh && \
GPU=0 NUM_SHARDS=12 SHARDS="9 10 11" bash \
  experiments/weighted_astar_v1/run_phase39_integrity_full_n5_fallback_gpu.sh && \
bash experiments/weighted_astar_v1/combine_phase39_integrity_full_n5_fallback.sh
```

If a different GPU is free, change only `GPU=0`; do not change targets, shards,
budgets, policies, or seeds.

## Outputs

```text
work/weighted_astar_paroutes_n5/full_n5_final_v1/
  phase39_integrity_fallback_v1/
    freeze_manifest.json
    stage1_failure_targets.jsonl
    legacy_raw_union/
    retrostar_global/
    retrostar_branch_conditional/
    summary.json
    per_target.jsonl
```

The combiner rejects incomplete or duplicate shard coverage, Stage-3 targets
not selected from Stage-2 failures, altered namespaces or budgets, request-limit
violations, changed source hashes, legacy-action reuse, and incomplete
reconstruction of the fixed 10,000-target cohort.
