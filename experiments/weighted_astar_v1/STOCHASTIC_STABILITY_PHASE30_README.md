# Dev50 stochastic stability audit (Phase 30)

This phase measures seed sensitivity of the two stochastic search baselines on
the existing 50-target development set. It does not tune any parameter and
does not replace the fixed Confirmatory-500 results.

Seed 42 is reused from the frozen Phase-23 MCTS and Phase-26 MEEA*-style runs.
Only seeds 7 and 2026 are new. Each seed keeps Dual-5+5, generator-score,
branch-balanced probabilities, 100 logical requests, 300 seconds, and all
method-specific search parameters unchanged.

The MEEA runner retains its existing development-only claim-policy enum;
seed/run identity is recorded by the output path and frozen run configuration.

Use two terminals so that each GPU runs one method sequentially:

```bash
cd ~/deepseek/DGTA_NG
GPU=0 METHOD=mcts bash experiments/weighted_astar_v1/run_stochastic_dev50_method.sh
```

```bash
cd ~/deepseek/DGTA_NG
GPU=1 METHOD=meea bash experiments/weighted_astar_v1/run_stochastic_dev50_method.sh
```

When both finish:

```bash
cd ~/deepseek/DGTA_NG
python experiments/weighted_astar_v1/smoke_test_stochastic_dev50.py
bash experiments/weighted_astar_v1/combine_stochastic_dev50.sh
```

Expected dual-GPU wall time is governed by MCTS and is roughly 2.5--3.5 hours
based on the existing seed-42 development run. Persistent caches are isolated
by method, seed, and shard. Timings remain descriptive; a separate cold-cache
protocol is still required for a fair wall-clock comparison.

Return:

```text
work/weighted_astar_paroutes_n5/stochastic_dev50_v1/analysis/summary.json
```
