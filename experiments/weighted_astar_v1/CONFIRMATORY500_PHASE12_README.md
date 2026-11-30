# PaRoutes n5 Independent Confirmatory-500

This phase freezes and evaluates a second 500-target cohort without changing the model, stock, search code, cascade, budgets, or seed.

The cohort is parent locked-target positions `[500, 1000)`. The first Pilot-500 used positions `[0, 500)`, so the two cohorts are disjoint by construction. Selection uses source position only and does not inspect confirmatory outcomes or route labels.

## Prerequisites

The Phase-10 fallback and Phase-11 direct-baseline files must already be installed. This package does not modify the five core files hashed by the parent lock.

## Validate scripts

```bash
cd ~/deepseek/DGTA_NG

python -m py_compile \
  experiments/weighted_astar_v1/freeze_paroutes_confirmatory500.py

bash -n experiments/weighted_astar_v1/run_freeze_confirmatory500.sh
bash -n experiments/weighted_astar_v1/run_confirmatory500_weighted_astar_shard.sh
bash -n experiments/weighted_astar_v1/run_confirmatory500_fallback_shard.sh
bash -n experiments/weighted_astar_v1/run_confirmatory500_direct_baseline_shard.sh
bash -n experiments/weighted_astar_v1/combine_confirmatory500_direct_baseline.sh
```

## 1. Freeze the second cohort

```bash
bash experiments/weighted_astar_v1/run_freeze_confirmatory500.sh
```

Review:

```text
work/weighted_astar_paroutes_n5/confirmatory500_v1/lock_manifest.json
```

It must report 500 records, parent positions 500 through 999, and parent lock SHA-256 `ab327e99faa7fa7c90447f41e3ec3e2a2df7b48602ed0474153bb05147d4ec98`.

## 2. Stage 1: Weighted A*

Run in two tmux sessions:

```bash
GPU=0 SHARD=0 bash \
  experiments/weighted_astar_v1/run_confirmatory500_weighted_astar_shard.sh
```

```bash
GPU=1 SHARD=1 bash \
  experiments/weighted_astar_v1/run_confirmatory500_weighted_astar_shard.sh
```

Review before continuing:

```text
work/weighted_astar_paroutes_n5/confirmatory500_v1/weighted_astar/shard_0_of_2/summary.json
work/weighted_astar_paroutes_n5/confirmatory500_v1/weighted_astar/shard_1_of_2/summary.json
```

Each file must report `counts.completed = 250`.

## 3. Frozen fallbacks

Stage 2:

```bash
GPU=0 SHARD=0 STAGE=2 bash experiments/weighted_astar_v1/run_confirmatory500_fallback_shard.sh
GPU=1 SHARD=1 STAGE=2 bash experiments/weighted_astar_v1/run_confirmatory500_fallback_shard.sh
```

After both Stage-2 summaries have been checked, run Stage 3:

```bash
GPU=0 SHARD=0 STAGE=3 bash experiments/weighted_astar_v1/run_confirmatory500_fallback_shard.sh
GPU=1 SHARD=1 STAGE=3 bash experiments/weighted_astar_v1/run_confirmatory500_fallback_shard.sh
```

## 4. Direct Retro*-0 paired baseline

After the three-stage Weighted-first cascade is complete, fill the missing direct-Global outcomes:

```bash
GPU=0 SHARD=0 MODE=global bash experiments/weighted_astar_v1/run_confirmatory500_direct_baseline_shard.sh
GPU=1 SHARD=1 MODE=global bash experiments/weighted_astar_v1/run_confirmatory500_direct_baseline_shard.sh
```

Then fill only direct-Global failures not already covered by Stage 3:

```bash
GPU=0 SHARD=0 MODE=conditional bash experiments/weighted_astar_v1/run_confirmatory500_direct_baseline_shard.sh
GPU=1 SHARD=1 MODE=conditional bash experiments/weighted_astar_v1/run_confirmatory500_direct_baseline_shard.sh
```

Finally:

```bash
bash experiments/weighted_astar_v1/combine_confirmatory500_direct_baseline.sh
```

Authoritative paired comparison:

```text
work/weighted_astar_paroutes_n5/confirmatory500_v1/direct_retrostar_baseline/comparison.json
```

Success rate and logical search requests are the primary comparisons. Logged elapsed time and DGTA cache statistics remain descriptive because the reconstructed direct baseline reuses persistent caches from the Weighted-first cascade.
