# Full PaRoutes n5 two-stage fallback (Phase 33)

Phase 33 continues only the 1,600 frozen failures of the final Phase-32
Weighted A* run. It does not rerun or retune Stage 1.

The frozen cascade is:

1. Stage 1: existing generator-balanced Weighted A* result (8,400/10,000).
2. Stage 2: learned-reranker Global Retro*-0 on the 1,600 failures.
3. Stage 3: learned-reranker branch-conditional Retro*-0 only on Stage-2 failures.

Each fallback stage keeps the historical `100 logical requests / 300 seconds`
budget and seed 42. The final cascade is an extra-budget coverage result, not a
same-budget replacement for the controlled single-stage comparison.

## 1. Install and CPU preflight

```bash
cd ~/deepseek/DGTA_NG
unzip -o weighted_astar_v1_full_n5_fallback_phase33.zip -d .

python -m py_compile \
  experiments/weighted_astar_v1/full_n5_fallback_protocol.py \
  experiments/weighted_astar_v1/smoke_test_full_n5_fallback.py

python experiments/weighted_astar_v1/smoke_test_full_n5_fallback.py

bash -n experiments/weighted_astar_v1/run_freeze_full_n5_fallback.sh
bash -n experiments/weighted_astar_v1/run_full_n5_fallback_shard.sh
bash -n experiments/weighted_astar_v1/run_full_n5_fallback_gpu.sh
bash -n experiments/weighted_astar_v1/combine_full_n5_fallback.sh
```

The smoke test must report `PASS`.

## 2. Freeze exactly 1,600 inputs

```bash
bash experiments/weighted_astar_v1/run_freeze_full_n5_fallback.sh
```

Check that the manifest reports:

```text
stage1_successes = 8400
stage1_failures  = 1600
num_shards       = 4
```

The command verifies the frozen Phase-32 summary, per-target file and freeze
manifest hashes before writing any Phase-33 input.

## 3. Run on two A800 GPUs

GPU 0 terminal:

```bash
GPU=0 WORKERS_PER_GPU=2 bash experiments/weighted_astar_v1/run_full_n5_fallback_gpu.sh
```

GPU 1 terminal:

```bash
GPU=1 WORKERS_PER_GPU=2 bash experiments/weighted_astar_v1/run_full_n5_fallback_gpu.sh
```

Each queue runs Stage 2 and then Stage 3 for its two deterministic shards.
Expected wall time is roughly 2--3 days with two workers per GPU. If GPU or host
memory is shared, use `WORKERS_PER_GPU=1`; expected time becomes roughly 4--6
days. Output is target-atomic and resumable by rerunning the same command.

Monitor:

```bash
pgrep -af 'run_syntheseus_retrostar_pilot.py'
tail -n 30 work/weighted_astar_paroutes_n5/full_n5_final_v1/phase33_fallback_v1/retrostar_global/shard_0_of_4/run.log
```

## 4. Strictly combine after all four queues finish

```bash
bash experiments/weighted_astar_v1/combine_full_n5_fallback.sh
```

Return these files:

```text
work/weighted_astar_paroutes_n5/full_n5_final_v1/phase33_fallback_v1/summary.json
work/weighted_astar_paroutes_n5/full_n5_final_v1/phase33_fallback_v1/per_target.jsonl
```

The combiner rejects incomplete shards, Stage-3 targets that were not Stage-2
failures, request-limit violations, changed software/assets, duplicate targets,
or any failure to reconstruct all 10,000 original targets.

