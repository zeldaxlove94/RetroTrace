#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:?Set GPU=0 or 1}"
NUM_SHARDS="${NUM_SHARDS:-6}"
SHARDS="${SHARDS:?Set SHARDS, for example '0 2 4'}"

pids=()
for shard in $SHARDS; do
  if pgrep -af "run_integrity_weighted_astar_pilot.py.*--shard-index ${shard}([[:space:]]|$)" >/dev/null; then
    echo "refusing duplicate active shard: $shard" >&2
    exit 3
  fi
  echo "launching GPU=$GPU shard=$shard/$NUM_SHARDS"
  GPU="$GPU" NUM_SHARDS="$NUM_SHARDS" SHARD="$shard" \
    bash experiments/weighted_astar_v1/run_phase36_integrity_confirm500_shard.sh &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
exit "$status"
