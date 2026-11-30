# Phase 32B — final-policy single-stage Retro*-0 on Confirmatory-500

This post-hoc baseline fills the canonical best-first row in Main Table 1. It
uses the already frozen Phase-19 Confirmatory-500 targets and does not inspect
outcomes while selecting the protocol.

Frozen settings:

- official PaRoutes n5 stock;
- DGTA Dual-5+5 generator-score candidates;
- branch-balanced probabilities;
- Syntheseus Retro*-0 with constant-zero value function;
- negative-log policy reaction cost;
- first stock-connected solution stopping condition;
- 100 logical reaction-model requests and 300 seconds per target;
- seed 42;
- two deterministic modulo shards with isolated persistent caches.

The baseline must not be started while Phase 32 is using both GPUs, because
the 300-second wall-time cap would make both evaluations sensitive to the
additional GPU contention.

## Install and CPU-only validation

```bash
cd ~/deepseek/DGTA_NG
unzip -o weighted_astar_v1_retrostar_confirm500_phase32b.zip -d .

python -m py_compile \
  experiments/weighted_astar_v1/run_syntheseus_retrostar_pilot.py \
  experiments/weighted_astar_v1/retrostar_confirm500_protocol.py \
  experiments/weighted_astar_v1/smoke_test_retrostar_confirm500_protocol.py

python experiments/weighted_astar_v1/smoke_test_invalid_candidate_filter.py
python experiments/weighted_astar_v1/smoke_test_retrostar_confirm500_protocol.py
bash -n \
  experiments/weighted_astar_v1/run_freeze_retrostar_confirm500.sh \
  experiments/weighted_astar_v1/run_retrostar_confirm500_shard.sh \
  experiments/weighted_astar_v1/combine_retrostar_confirm500.sh

bash experiments/weighted_astar_v1/run_freeze_retrostar_confirm500.sh
```

The freeze command is CPU-only and may be run while Phase 32 is active. Stop
after it prints the protocol manifest; do not start the GPU shards yet.

## Run after Phase 32 finishes

GPU 0:

```bash
GPU=0 SHARD=0 bash experiments/weighted_astar_v1/run_retrostar_confirm500_shard.sh
```

GPU 1:

```bash
GPU=1 SHARD=1 bash experiments/weighted_astar_v1/run_retrostar_confirm500_shard.sh
```

Both shard runners are per-target resumable. Do not use `--overwrite` and do
not share their cache directories.

After both shards finish:

```bash
bash experiments/weighted_astar_v1/combine_retrostar_confirm500.sh
```

Return these files:

```text
work/weighted_astar_paroutes_n5/simplified_confirm500_v1/retrostar_single_stage_v1/protocol_manifest.json
work/weighted_astar_paroutes_n5/simplified_confirm500_v1/retrostar_single_stage_v1/summary.json
work/weighted_astar_paroutes_n5/simplified_confirm500_v1/retrostar_single_stage_v1/paired_comparison.json
```

The combined summary rejects target gaps, target overlap, code or asset hash
changes, configuration drift, request overshoot, and disagreement between
search success and exported stock-connected routes.
