#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
GPU="${GPU:-0}"
PHASE="work/weighted_astar_chembl1000_v1/phase40_integrity_v1"
mkdir -p "$PHASE"
exec 8>"$PHASE/gpu_${GPU}_launcher.lock"
flock -n 8 || { echo "Phase 40 already has a launcher on GPU=$GPU" >&2; exit 3; }
echo "Phase 40: GPU=$GPU; 1000 targets; 12 shards; 3 concurrent processes"
free -h
df -h .
nvidia-smi -i "$GPU" --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
AVAILABLE_KB="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
if [[ -z "$AVAILABLE_KB" || "$AVAILABLE_KB" -lt 67108864 ]]; then
  echo "Three copies of the 23-million-entry stock require at least 64 GiB available host RAM; free memory before resuming" >&2
  exit 4
fi
python experiments/weighted_astar_v1/smoke_test_phase40_integrity_chembl.py
bash experiments/weighted_astar_v1/run_freeze_phase40_integrity_chembl.sh
GPU="$GPU" bash experiments/weighted_astar_v1/run_phase40_integrity_chembl_smoke.sh
for batch in "0 1 2" "3 4 5" "6 7 8" "9 10 11"; do
  GPU="$GPU" NUM_SHARDS=12 SHARDS="$batch" bash experiments/weighted_astar_v1/run_phase40_integrity_chembl_gpu.sh
done
bash experiments/weighted_astar_v1/combine_phase40_integrity_chembl.sh
