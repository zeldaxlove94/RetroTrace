#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:?Set GPU index}"
NUM_SHARDS="${NUM_SHARDS:-12}"
SHARDS="${SHARDS:?Set exactly 1-3 shard indices, for example '0 1 2'}"

read -r -a SHARD_ARRAY <<< "$SHARDS"
if [[ "$NUM_SHARDS" -ne 12 ]]; then
  echo "Phase 38 is frozen to NUM_SHARDS=12" >&2
  exit 2
fi
if [[ "${#SHARD_ARRAY[@]}" -lt 1 || "${#SHARD_ARRAY[@]}" -gt 3 ]]; then
  echo "Launch between one and three Phase-38 processes per GPU" >&2
  exit 2
fi

pids=()
for shard in "${SHARD_ARRAY[@]}"; do
  if pgrep -af "run_integrity_weighted_astar_pilot.py.*phase38_integrity_full_n5_v1.*--shard-index ${shard}([[:space:]]|$)" >/dev/null; then
    echo "refusing duplicate active Phase-38 shard: $shard" >&2
    exit 3
  fi
  echo "launching Phase-38 GPU=$GPU shard=$shard/$NUM_SHARDS"
  GPU="$GPU" NUM_SHARDS="$NUM_SHARDS" SHARD="$shard" \
    bash experiments/weighted_astar_v1/run_phase38_integrity_full_n5_shard.sh &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
exit "$status"
