# PaRoutes n5 Locked Pilot-500 Protocol

> Frozen on: 2026-09-28, before inspecting outcomes beyond the 10-target operational check.

## Purpose

Estimate Stage-1 Weighted A* success rate, request usage, wall-clock cost, cache behavior, and termination distribution before allocating resources to the complete 9,950-target evaluation.

This pilot is a compute-allocation checkpoint. It must not be used to change model checkpoints, candidate generation, probability definitions, search weights, budgets, fallback rules, or any other method parameter.

## Parent lock

- Parent schema: `dgta-paroutes-locked-search-eval-v1`
- Locked target file: `work/weighted_astar_paroutes_n5/locked_eval_v1/locked_targets.jsonl`
- Locked target SHA-256: `717b116a5d285d3b33f450880ac1ab2c025d1e1d8e68ca1a674e098fe294355e`
- Parent population: 9,950 targets
- Model manifest fingerprint: `34b674ee7c9a4fc048c3f03788ae88cf53d73ca67a645ba554f95fd7dc812ce9`

## Deterministic cohort

- Select the first 500 records in the frozen locked-target file, preserving source order.
- Use two parity shards over the full locked file.
- Shard 0 contributes its first 250 targets.
- Shard 1 contributes its first 250 targets.
- The 10 targets already inspected for operational validation remain included.
- No target is added, removed, or replaced based on outcome, complexity, runtime, or cache status.

Because each shard already contains five completed targets, the next invocation processes 245 new targets per shard. The expected final summary count is exactly 250 per shard and 500 combined.

## Frozen Stage-1 configuration

- Algorithm: AND-state Weighted A*
- Weight: 1.5
- Heuristic: molecular complexity
- Step penalty: 0
- Branch mode: dual
- Probability mode: global softmax
- Expansion request limit: 100 per target
- Time limit: 300 seconds per target
- Explicit depth limit: none
- Seed: 42
- Cache policy: shard-local persistent cache

## Interpretation policy

- Report the combined 500-target success rate with a binomial confidence interval.
- Report per-shard and combined request counts, elapsed time, cache hits/misses, route lengths, and termination reasons.
- Treat the result as `LOCKED_PILOT_500`, not as the complete PaRoutes n5 benchmark.
- Do not tune the method from these outcomes.
- If the full 9,950-target run is later completed, report the full result as primary and identify the first 500 as the resource-planning pilot.
- At `n=500`, the worst-case approximate 95% success-rate margin of error is about ±4.4 percentage points.

## Completion criterion

Both files below must report `counts.completed = 250` with identical parent target, stock, model, runner, and search-core hashes:

```text
work/weighted_astar_paroutes_n5/locked_eval_v1/weighted_astar/shard_0_of_2/summary.json
work/weighted_astar_paroutes_n5/locked_eval_v1/weighted_astar/shard_1_of_2/summary.json
```

## Stage-1 outcome recorded 2026-09-29

- Completion: 250/250 in each shard; all frozen hashes matched.
- Stock-connected routes: 326/500 = 65.20%.
- Wilson 95% confidence interval: 60.92%–69.24%.
- Frozen-budget failures passed to Stage 2: 174.
- Full analysis: `work/weighted_astar_paroutes_n5/locked_eval_v1/PILOT500_STAGE1_REPORT.md`.

This outcome must not be used to modify the frozen cascade. It is used only to continue the already specified Stage-2/3 fallback and to decide later whether to allocate compute to all 9,950 targets.

## Stage-2 outcome recorded 2026-09-29

- Stage-2 input: 174 Stage-1 failures.
- Global-softmax Retro*-0 recovered 30/174 = 17.24%.
- Cumulative cascade success: 356/500 = 71.20%.
- Remaining targets passed to Stage 3: 144.
- Full analysis: `work/weighted_astar_paroutes_n5/locked_eval_v1/PILOT500_STAGE2_REPORT.md`.

No configuration was changed after Stage-1 outcomes were observed.

## Stage-3 and final outcome recorded 2026-09-30

- Stage-3 input: 144 Stage-2 failures.
- Branch-conditional Retro*-0 recovered 28/144 = 19.44%.
- Final cascade: 384/500 = 76.80%.
- Final Wilson 95% confidence interval: 72.90%–80.29%.
- Final failures: 116.
- Total requests/calls: 53,318.
- Aggregate compute: 32.88 GPU-hours.
- Full analysis: `work/weighted_astar_paroutes_n5/locked_eval_v1/PILOT500_FINAL_CASCADE_REPORT.md`.

The 500-target cascade is complete. No further method tuning is permitted from these outcomes.

## Direct Retro*-0 paired baseline recorded 2026-10-06

- Direct `Global Retro*-0 -> Branch-conditional Retro*-0`: 362/500 = 72.40%.
- Weighted-first frozen cascade: 384/500 = 76.80%.
- Paired difference: +22 targets and +4.40 percentage points for Weighted-first.
- Discordant pairs: Weighted-first only 22; Direct only 0.
- Exact paired McNemar p-value: `4.76837158203125e-07`.
- Logical search requests/calls: 53,318 for Weighted-first versus 64,475 for Direct.
- Weighted-first reduced requests by 11,157 = 17.30% relative to Direct.

The paired Pilot-500 result supports keeping Weighted A* as the first cascade stage. Logged elapsed time is descriptive rather than a fair cold-start comparison because the reconstructed Direct baseline reuses persistent caches from the completed fallback runs. The next step is an independently frozen second cohort of 500 targets, not parameter tuning on this cohort.

