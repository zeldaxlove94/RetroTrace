# Full PaRoutes n5 final Stage-1 evaluation (Phase 32)

This phase runs the frozen simplified Weighted A* Stage 1 on all 10,000
official PaRoutes n5 targets. It is a final standard-scale evaluation. No
parameter or model selection is permitted from its results.

The run uses four deterministic shards. By default each A800 launches two
processes (about 34 GB based on the observed 17 GB/process footprint). If the
server becomes shared or host RAM is constrained, set `WORKERS_PER_GPU=1`;
each GPU will then process its two shards sequentially without changing the
evaluation results.

Prepare once:

```bash
cd ~/deepseek/DGTA_NG
mkdir -p work/weighted_astar_paroutes_n5/full_n5_final_v1
python -u experiments/weighted_astar_v1/prepare_full_n5_final.py \
  --targets /home/lyq/deepseek/PaRoutes-main/data/n5-targets.txt \
  --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
  --model-manifest work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json \
  --runner experiments/weighted_astar_v1/run_weighted_astar_pilot.py \
  --search-core experiments/weighted_astar_v1/weighted_astar.py \
  --output-dir work/weighted_astar_paroutes_n5/full_n5_final_v1 \
  | tee work/weighted_astar_paroutes_n5/full_n5_final_v1/freeze.log
```

Run in two terminals:

```bash
GPU=0 WORKERS_PER_GPU=2 bash experiments/weighted_astar_v1/run_full_n5_stage1_gpu.sh
```

```bash
GPU=1 WORKERS_PER_GPU=2 bash experiments/weighted_astar_v1/run_full_n5_stage1_gpu.sh
```

Expected wall time is roughly 2.5–4.5 days with two workers per GPU, subject to
generation throughput and the fraction of targets reaching the 300 s limit.
The runners are atomic and resumable: rerun the same command after interruption.

After all four shards finish:

```bash
bash experiments/weighted_astar_v1/combine_full_n5_stage1.sh
```

Return:

```text
work/weighted_astar_paroutes_n5/full_n5_final_v1/stage1_summary.json
```

Only after this summary is frozen will fallback targets and Phase 33 be built.
