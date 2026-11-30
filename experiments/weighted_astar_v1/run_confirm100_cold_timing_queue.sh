#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:-0}"
SHARD="${SHARD:?Set SHARD=0 or SHARD=1}"
METHODS="${METHODS:-weighted meea mcts}"
BASE="work/weighted_astar_paroutes_n5/confirm100_cold_timing_v1"
mkdir -p "$BASE/barriers"

for METHOD in $METHODS; do
  GPU="$GPU" SHARD="$SHARD" METHOD="$METHOD" \
    bash experiments/weighted_astar_v1/run_confirm100_cold_timing_shard.sh
  touch "$BASE/barriers/${METHOD}_shard_${SHARD}.done"
  echo "Waiting for the other shard after $METHOD..."
  while [[ ! -f "$BASE/barriers/${METHOD}_shard_0.done" || \
           ! -f "$BASE/barriers/${METHOD}_shard_1.done" ]]; do
    sleep 15
  done
done

echo "Cold timing queue complete for GPU=$GPU SHARD=$SHARD"
