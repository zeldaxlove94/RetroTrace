#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
GPU="${GPU:-0}"
PHASE=work/weighted_astar_paroutes_n5/simplified_confirm500_v1/phase41_branch_ablation_v1
mkdir -p "$PHASE"
exec 8>"$PHASE/gpu_${GPU}_launcher.lock"
flock -n 8 || { echo "Phase 41 already active on GPU=$GPU" >&2; exit 3; }
nvidia-smi -i "$GPU" --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
free -h
df -h .
python experiments/weighted_astar_v1/smoke_test_phase41_branch_ablation.py
python -u experiments/weighted_astar_v1/phase41_branch_ablation_protocol.py freeze
for arm in product edit; do
  mkdir -p "$PHASE/smoke/$arm"
  CUDA_VISIBLE_DEVICES="$GPU" python -u experiments/weighted_astar_v1/run_phase41_branch_ablation.py \
    --manifest "$PHASE/freeze_manifest.json" --arm "$arm" --role smoke \
    2>&1 | tee -a "$PHASE/smoke/$arm/run.log"
done
for arm in product edit; do
  for batch in "0 1 2" "3 4 5"; do
    pids=()
    for shard in $batch; do
      echo "launching Phase-41 GPU=$GPU arm=$arm shard=$shard/6"
      GPU="$GPU" ARM="$arm" SHARD="$shard" bash experiments/weighted_astar_v1/run_phase41_branch_ablation_shard.sh &
      pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do if ! wait "$pid"; then status=1; fi; done
    if [[ "$status" -ne 0 ]]; then exit "$status"; fi
  done
done
bash experiments/weighted_astar_v1/combine_phase41_branch_ablation.sh
