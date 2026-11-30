# Simplified complete-cascade confirmation (Phase 20)

This experiment answers one question only: does the frozen
generator-balanced Stage-1 policy improve the complete three-stage cascade on
the same untouched Phase-19 Confirmatory-500?

The two Stage-1 failure sets contain 130 and 102 targets, with 74 in common.
Retro*-0 is therefore run once on their 158-target union. Deterministic
fallback outcomes are shared when reconstructing the two logical cascades.
There is no further Stage-1 or fallback tuning.

## 1. Install and validate

```bash
unzip -o simplified_cascade_phase20.zip -d .

python -m py_compile \
  experiments/weighted_astar_v1/simplified_cascade_protocol.py

bash -n experiments/weighted_astar_v1/run_freeze_simplified_cascade.sh
bash -n experiments/weighted_astar_v1/run_simplified_cascade_fallback_shard.sh
bash -n experiments/weighted_astar_v1/run_simplified_cascade_shard.sh
bash -n experiments/weighted_astar_v1/compare_simplified_cascade.sh
```

## 2. Freeze Phase 20

```bash
bash experiments/weighted_astar_v1/run_freeze_simplified_cascade.sh
```

The freeze must report 130 original failures, 102 simplified failures, 74
intersection failures, and 158 union failures.

## 3. Run both shards in parallel

GPU 0:

```bash
GPU=0 SHARD=0 bash experiments/weighted_astar_v1/run_simplified_cascade_shard.sh
```

GPU 1:

```bash
GPU=1 SHARD=1 bash experiments/weighted_astar_v1/run_simplified_cascade_shard.sh
```

Each command runs Stage 2 and then Stage 3 for its shard. All outputs are
resumable. Stage 2 reuses the existing learned-global expansion cache; this
changes wall-clock time but not logical request counts.

## 4. Compare after both shards finish

```bash
bash experiments/weighted_astar_v1/compare_simplified_cascade.sh
```

Upload this single file:

```text
work/weighted_astar_paroutes_n5/simplified_confirm500_v1/simplified_cascade_v1/comparison.json
```
