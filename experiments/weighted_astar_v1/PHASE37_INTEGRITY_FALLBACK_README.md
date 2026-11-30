# Phase 37: integrity-corrected Confirmatory-500 fallback

## Purpose

Phase 37 measures the complete frozen cascade after the integrity correction:

1. the existing Phase-36 generator-balanced Weighted A* result;
2. learned-reranker Global Retro*-0 on exactly its 204 failures;
3. learned-reranker branch-conditional Retro*-0 only on Stage-2 failures.

Both fallback stages apply the same necessary heavy-element atom-source filter
before actions enter search. Filtering creates stage-specific cache namespaces;
legacy caches may supply raw branch candidates, but legacy ranked actions are
never reused. No fallback parameter is selected from Phase-36 outcomes.

The cascade has extra stage budgets. It is a coverage result, not a same-budget
replacement for the four-method single-stage comparison.

## Install and preflight

```bash
cd ~/deepseek/DGTA_NG
sha256sum weighted_astar_v1_phase37_integrity_fallback_v1.zip
unzip -o weighted_astar_v1_phase37_integrity_fallback_v1.zip -d .

python -m py_compile \
  experiments/weighted_astar_v1/run_phase37_integrity_fallback_wrapper.py \
  experiments/weighted_astar_v1/phase37_integrity_fallback_protocol.py \
  experiments/weighted_astar_v1/smoke_test_phase37_integrity_fallback.py

python experiments/weighted_astar_v1/smoke_test_phase37_integrity_fallback.py

for script in \
  experiments/weighted_astar_v1/run_freeze_phase37_integrity_fallback.sh \
  experiments/weighted_astar_v1/run_phase37_integrity_fallback_shard.sh \
  experiments/weighted_astar_v1/run_phase37_integrity_fallback_gpu.sh \
  experiments/weighted_astar_v1/combine_phase37_integrity_fallback.sh; do
  bash -n "$script"
done
```

The smoke test must report `status: PASS`; all shell checks must exit silently.

## Freeze the 204 Stage-1 failures

```bash
bash experiments/weighted_astar_v1/run_freeze_phase37_integrity_fallback.sh
```

The manifest must report 500 records, 296 Stage-1 successes, 204 failures, and
six shards. The freeze command verifies the authoritative Phase-36 summary hash
`c30ecc...a375` before selecting any fallback target.

## Run with one free A800

Run three processes at a time. The second batch starts only after the first
batch exits successfully; combination then runs automatically.

```bash
GPU=1 NUM_SHARDS=6 SHARDS="0 2 4" bash \
  experiments/weighted_astar_v1/run_phase37_integrity_fallback_gpu.sh && \
GPU=1 NUM_SHARDS=6 SHARDS="1 3 5" bash \
  experiments/weighted_astar_v1/run_phase37_integrity_fallback_gpu.sh && \
bash experiments/weighted_astar_v1/combine_phase37_integrity_fallback.sh
```

Every shard runs Stage 2 and then conditionally runs Stage 3. Target records are
atomic and resumable: rerun the same command after an interruption.

## Outputs

```text
work/weighted_astar_paroutes_n5/simplified_confirm500_v1/
  phase37_integrity_fallback_v1/
    freeze_manifest.json
    stage1_failure_targets.jsonl
    summary.json
    per_target.jsonl
```

The combiner rejects changed source hashes, incomplete shard coverage, Stage-3
targets not selected from Stage-2 failures, cache namespace changes, legacy
action reuse, request-limit violations, duplicates, and incomplete reconstruction
of the fixed 500-target cohort.
