# Confirmatory-100 application cold-start timing (Phase 31)

This phase measures search elapsed time for the frozen simplified Weighted A*,
MEEA*-style, and first-solution MolSetMCTS configurations. It is a post-hoc
resource audit and does not replace the frozen Confirmatory-500 success rates.

The 100 targets are selected from the fixed Phase-19 Confirmatory-500 by an
outcome-independent salted SHA-256 rule. Each method uses two matched 50-target
shards, 100 logical requests, 300 seconds, seed 42, Dual-5+5,
generator-score ranking, and branch-balanced probabilities.

"Cold start" means each method/shard begins with an empty, isolated DGTA
persistent cache. Memoization within a run remains enabled because it is part
of normal search execution. Per-target elapsed time includes search and DGTA
generation but excludes one-time model loading. OS page cache is not forcibly
cleared, so the paper should call this application-level cold-start timing.

Prepare once:

```bash
cd ~/deepseek/DGTA_NG
mkdir -p work/weighted_astar_paroutes_n5/confirm100_cold_timing_v1
python -u experiments/weighted_astar_v1/prepare_confirm100_cold_timing.py \
  --source work/weighted_astar_paroutes_n5/simplified_confirm500_v1/targets.jsonl \
  --output-dir work/weighted_astar_paroutes_n5/confirm100_cold_timing_v1 \
  | tee work/weighted_astar_paroutes_n5/confirm100_cold_timing_v1/freeze.log
```

Run in two terminals. The barrier keeps both GPUs on the same method before
advancing from Weighted A* to MEEA and then MCTS.

```bash
GPU=0 SHARD=0 bash experiments/weighted_astar_v1/run_confirm100_cold_timing_queue.sh
```

```bash
GPU=1 SHARD=1 bash experiments/weighted_astar_v1/run_confirm100_cold_timing_queue.sh
```

After both queues finish:

```bash
bash experiments/weighted_astar_v1/combine_confirm100_cold_timing.sh
```

Return:

```text
work/weighted_astar_paroutes_n5/confirm100_cold_timing_v1/summary.json
```
