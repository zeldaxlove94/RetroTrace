#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
GPU="${GPU:-0}"
NUM_SHARDS="${NUM_SHARDS:-12}"
SHARDS="${SHARDS:?Set one to three shard indices}"
read -r -a SHARD_ARRAY <<< "$SHARDS"
if [[ "$NUM_SHARDS" -ne 12 || "${#SHARD_ARRAY[@]}" -lt 1 || "${#SHARD_ARRAY[@]}" -gt 3 ]]; then
  echo "Phase 40 requires 12 shards, with at most three processes per GPU" >&2
  exit 2
fi
declare -A seen=()
for shard in "${SHARD_ARRAY[@]}"; do
  if [[ ! "$shard" =~ ^([0-9]|10|11)$ || -n "${seen[$shard]:-}" ]]; then
    echo "Invalid or duplicate shard: $shard" >&2
    exit 2
  fi
  seen[$shard]=1
  if pgrep -af "[r]un_phase40_integrity_chembl_wrapper.py.*--shard ${shard}([[:space:]]|$)" >/dev/null; then
    echo "Refusing duplicate active Phase-40 shard: $shard" >&2
    exit 3
  fi
done
pids=()
for shard in "${SHARD_ARRAY[@]}"; do
  echo "launching Phase-40 GPU=$GPU shard=$shard/12"
  GPU="$GPU" SHARD="$shard" NUM_SHARDS=12 bash experiments/weighted_astar_v1/run_phase40_integrity_chembl_shard.sh &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then status=1; fi
done
exit "$status"
