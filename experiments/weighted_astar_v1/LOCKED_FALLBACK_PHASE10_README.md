# Locked Pilot-500 Retro*-0 Fallback

This package adds an execution wrapper around the already frozen Retro*-0 runner. It does not modify any file hashed by `lock_manifest.json`.

## Files

- `locked_fallback_protocol.py`: verifies the parent lock and preceding-stage summary, deterministically writes only failed targets, freezes an execution manifest, and finalizes a correctly labelled locked summary.
- `run_locked_retrostar_fallback_shard.sh`: runs Stage 2 or Stage 3 on one GPU/shard with interruption-safe per-target resume.

The frozen Retro*-0 runner has a historical `PAROUTES_DEVELOPMENT_PILOT_ONLY` label. Its search implementation and hash remain unchanged. The new protocol records that historical label and emits `locked_summary.json` with the authoritative `LOCKED_PAROUTES_N5_EVALUATION` claim after validating every input and parameter.

## Install and validate

Extract the package at the repository root, then run:

```bash
cd ~/deepseek/DGTA_NG

python -m py_compile \
  experiments/weighted_astar_v1/locked_fallback_protocol.py

bash -n \
  experiments/weighted_astar_v1/run_locked_retrostar_fallback_shard.sh
```

## Stage 2

Run the two shards in separate tmux sessions:

```bash
GPU=0 SHARD=0 NUM_SHARDS=2 STAGE=2 \
  bash experiments/weighted_astar_v1/run_locked_retrostar_fallback_shard.sh
```

```bash
GPU=1 SHARD=1 NUM_SHARDS=2 STAGE=2 \
  bash experiments/weighted_astar_v1/run_locked_retrostar_fallback_shard.sh
```

The wrapper must select 79 failures from shard 0 and 95 failures from shard 1, for 174 Stage-2 targets in total. If those counts differ, it stops before loading the GPU model.

Authoritative outputs:

```text
work/weighted_astar_paroutes_n5/locked_eval_v1/retrostar_global/shard_0_of_2/locked_summary.json
work/weighted_astar_paroutes_n5/locked_eval_v1/retrostar_global/shard_1_of_2/locked_summary.json
```

Re-running the same command resumes completed target files. Do not use `--overwrite`.

## Stage 3

Run Stage 3 only after both Stage-2 `locked_summary.json` files exist and have been reviewed:

```bash
GPU=0 SHARD=0 NUM_SHARDS=2 STAGE=3 \
  bash experiments/weighted_astar_v1/run_locked_retrostar_fallback_shard.sh
```

```bash
GPU=1 SHARD=1 NUM_SHARDS=2 STAGE=3 \
  bash experiments/weighted_astar_v1/run_locked_retrostar_fallback_shard.sh
```

Authoritative outputs:

```text
work/weighted_astar_paroutes_n5/locked_eval_v1/retrostar_branch_conditional/shard_0_of_2/locked_summary.json
work/weighted_astar_paroutes_n5/locked_eval_v1/retrostar_branch_conditional/shard_1_of_2/locked_summary.json
```

