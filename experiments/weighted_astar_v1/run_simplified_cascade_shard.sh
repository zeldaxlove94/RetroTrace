#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:-0}"
SHARD="${SHARD:-0}"

GPU="$GPU" SHARD="$SHARD" STAGE=2 \
  bash experiments/weighted_astar_v1/run_simplified_cascade_fallback_shard.sh

GPU="$GPU" SHARD="$SHARD" STAGE=3 \
  bash experiments/weighted_astar_v1/run_simplified_cascade_fallback_shard.sh
