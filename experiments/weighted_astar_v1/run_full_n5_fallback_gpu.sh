#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:?Set GPU=0 or GPU=1}"
WORKERS_PER_GPU="${WORKERS_PER_GPU:-2}"
if [[ "$GPU" == "0" ]]; then
  SHARDS=(0 2)
elif [[ "$GPU" == "1" ]]; then
  SHARDS=(1 3)
else
  echo "GPU must be 0 or 1" >&2
  exit 2
fi
if [[ "$WORKERS_PER_GPU" != "1" && "$WORKERS_PER_GPU" != "2" ]]; then
  echo "WORKERS_PER_GPU must be 1 or 2" >&2
  exit 2
fi

run_one() {
  local shard="$1"
  GPU="$GPU" SHARD="$shard" NUM_SHARDS=4 \
    bash experiments/weighted_astar_v1/run_full_n5_fallback_shard.sh
}

if [[ "$WORKERS_PER_GPU" == "2" ]]; then
  run_one "${SHARDS[0]}" &
  PID0=$!
  run_one "${SHARDS[1]}" &
  PID1=$!
  wait "$PID0"
  wait "$PID1"
else
  run_one "${SHARDS[0]}"
  run_one "${SHARDS[1]}"
fi

echo "Phase 33 GPU queue complete: GPU=$GPU shards=${SHARDS[*]}"

