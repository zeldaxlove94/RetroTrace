#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
GPU="${GPU:-0}"
SHARD="${SHARD:?Set SHARD=0..11}"
NUM_SHARDS="${NUM_SHARDS:-12}"
if [[ "$NUM_SHARDS" -ne 12 || "$SHARD" -lt 0 || "$SHARD" -ge 12 ]]; then
  echo "Phase 40 requires NUM_SHARDS=12 and SHARD=0..11" >&2
  exit 2
fi
PHASE="work/weighted_astar_chembl1000_v1/phase40_integrity_v1"
OUT="$PHASE/stage1/shard_${SHARD}_of_12"
mkdir -p "$OUT"
exec 9>"$OUT/execution.lock"
flock -n 9 || { echo "Phase-40 shard $SHARD is already locked by another process" >&2; exit 3; }
CUDA_VISIBLE_DEVICES="$GPU" python -u experiments/weighted_astar_v1/run_phase40_integrity_chembl_wrapper.py \
  --freeze-manifest "$PHASE/freeze_manifest.json" --shard "$SHARD" \
  2>&1 | tee -a "$OUT/run.log"
