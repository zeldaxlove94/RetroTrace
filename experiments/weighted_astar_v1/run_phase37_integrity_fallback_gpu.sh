#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:?Set GPU index}"
NUM_SHARDS="${NUM_SHARDS:-6}"
SHARDS="${SHARDS:?Set SHARDS, for example '0 2 4'}"

pids=()
for shard in $SHARDS; do
  if pgrep -af "run_phase37_integrity_fallback_wrapper.py.*shard_${shard}_of_${NUM_SHARDS}" >/dev/null; then
    echo "refusing duplicate active Phase-37 shard: $shard" >&2
    exit 3
  fi
  echo "launching Phase-37 GPU=$GPU shard=$shard/$NUM_SHARDS"
  GPU="$GPU" NUM_SHARDS="$NUM_SHARDS" SHARD="$shard" \
    bash experiments/weighted_astar_v1/run_phase37_integrity_fallback_shard.sh &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
exit "$status"
