# Locked Pilot-500 Direct Retro*-0 Baseline

This phase reconstructs a fair direct `Global Retro*-0 -> Branch-conditional Retro*-0` baseline on the same frozen 500 targets. It reuses identical outcomes from the completed fallback stages and runs only missing complementary targets.

It does not modify any frozen model, search core, runner, probability mode, call budget, time budget, target, or stock.

The paired success-rate comparison and logical search-request comparison are valid. Logged elapsed time and DGTA cache-hit/model-call totals are descriptive only: reused Stage-2/3 runs share persistent caches with the completed Weighted-A* cascade, so they are not an independent cold-start timing baseline. A cold-start timing claim would require rerunning the full direct baseline with a new isolated cache.

## Validation

```bash
cd ~/deepseek/DGTA_NG
python -m py_compile \
  experiments/weighted_astar_v1/direct_retrostar_baseline_protocol.py
bash -n \
  experiments/weighted_astar_v1/run_locked_direct_retrostar_baseline_shard.sh
bash -n \
  experiments/weighted_astar_v1/combine_locked_direct_retrostar_baseline.sh
```

## Phase A: missing Global Retro*-0 outcomes

Run in two tmux sessions:

```bash
GPU=0 SHARD=0 MODE=global \
  bash experiments/weighted_astar_v1/run_locked_direct_retrostar_baseline_shard.sh
```

```bash
GPU=1 SHARD=1 MODE=global \
  bash experiments/weighted_astar_v1/run_locked_direct_retrostar_baseline_shard.sh
```

This evaluates 171 missing targets on shard 0 and 155 on shard 1. The existing 79/95 Global results are reused, producing a complete 250-target direct-Global summary per shard.

Review these before Phase B:

```text
work/weighted_astar_paroutes_n5/locked_eval_v1/direct_retrostar_baseline/direct_global/shard_0_of_2/locked_summary.json
work/weighted_astar_paroutes_n5/locked_eval_v1/direct_retrostar_baseline/direct_global/shard_1_of_2/locked_summary.json
```

Check `counts.stock_connected_route`, `rates.stock_connected_route`, and confirm that each file has `counts.completed = 250`.

## Phase B: missing branch-conditional outcomes

After reviewing both direct-Global summaries:

```bash
GPU=0 SHARD=0 MODE=conditional \
  bash experiments/weighted_astar_v1/run_locked_direct_retrostar_baseline_shard.sh
```

```bash
GPU=1 SHARD=1 MODE=conditional \
  bash experiments/weighted_astar_v1/run_locked_direct_retrostar_baseline_shard.sh
```

The wrapper selects only direct-Global failures not already covered by the completed Stage-3 run.

## Final comparison

```bash
bash experiments/weighted_astar_v1/combine_locked_direct_retrostar_baseline.sh
```

Authoritative output:

```text
work/weighted_astar_paroutes_n5/locked_eval_v1/direct_retrostar_baseline/comparison.json
```

The main fields are `counts`, `rates`, `paired_exact_mcnemar_p`, `totals.*.search_requests_or_calls`, and `comparison_scope`.

