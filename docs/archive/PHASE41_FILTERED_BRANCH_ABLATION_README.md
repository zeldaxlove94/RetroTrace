# Phase 41: final-policy filtered branch attribution

Reuse the frozen Phase-36 Dual-5+5 result (296/500, 25,569 requests) and run
Product-only-10 and Edit-only-10 on the exact same fixed 500 targets. This is a
post-hoc paired component ablation on an already evaluated cohort, not a new
independent confirmatory experiment. Phase-39/40 benchmark outcomes cannot
change parameters or target selection.

## Frozen policies

| Arm | Generated sequences per expansion | Beams | DGTA signal |
|---|---:|---:|---|
| Dual reference | 5 Edit + 5 Product | 5 per branch | genuine Edit conditioning |
| Product-only | 10 Product | 10 | bypass DGTA inference; empty confidence features; product prompt only |
| Edit-only | 10 Edit | 10 | genuine typed-edit conditioning |

All arms use generator-score ranking, branch-balanced probabilities, the same
online integrity filter, AND-state Weighted A*, w=1.5, complexity h, seed 42,
100 logical requests and 300 seconds. Single branches normalize all their
candidate mass within the sole active branch. Equal sequence caps do not imply
equal valid unique candidates, token counts or compute. This experiment can
test the Edit-branch package/complementarity, not isolate the typed-edit
predictor's causal effect. No matched no-DGTA Edit-generator training here.

Single-branch Beam-10 generations must be produced afresh. Do not truncate,
duplicate or combine the old Dual Beam-5 caches to fabricate ten candidates.
New single-branch caches persist within each arm/shard; old ranked actions and
legacy raw cache entries are never read. The reused Dual reference has different
cache exposure; report cache hit/timeout diagnostics and do not claim matched
runtime or compute. Some candidate counters are unavailable for the frozen
Dual arm and are explicitly null, not zero.

## Deployment

Requires the already installed Phase-40 package and unchanged core files.
Upload the Phase-41 zip to `~/deepseek/DGTA_NG`, then run in tmux:

```bash
cd ~/deepseek/DGTA_NG
unzip -o weighted_astar_v1_phase41_filtered_branch_ablation_v1.zip -d .
GPU=0 bash experiments/weighted_astar_v1/run_phase41_branch_ablation_all.sh
```

The command runs CPU regressions, freezes the original targets/stock/model/
Dual reference and exact code identity, then performs isolated one-target GPU
smokes for both new arms. A normal search failure is allowed; engineering
failure stops execution. Formal execution uses three processes on GPU 0,
six shards per arm (84/83 targets), two batches of Product-only followed by two
batches of Edit-only. Both adapters remain loaded, as in the original expander;
only the configured branch generates candidates. Product-only never invokes
the DGTA predictor. Smoke caches/results are separate from formal outputs.

Beam-10 uses more temporary GPU memory than Beam-5. Stop and report any OOM;
do not silently change beams, candidates, concurrency or budgets after outcomes.
Each arm has a pinned isolated cache namespace and configuration fingerprint.
Rerun the same all-in-one command after interruption; completed targets resume.

## Outputs and analysis

```text
work/weighted_astar_paroutes_n5/simplified_confirm500_v1/phase41_branch_ablation_v1/
  freeze_manifest.json
  product/shard_0_of_6/raw_runner/targets/*.json
  ...
  edit/shard_5_of_6/raw_runner/summary.json
  paired_comparison.json
  per_target.jsonl
```

The comparison reports three success rates/Wilson CIs, requests, timeouts,
candidate/filter metrics, and exactly two primary paired tests: Dual vs Product
and Dual vs Edit. Use two-sided exact McNemar, with Holm correction across the
two tests. Retain negative or non-significant results; never tune the frozen
main system or drop an unfavorable arm.

After freezing results, continue route-quality reconstruction and case-study
selection. This scheduling change does not alter the first paper's method.
