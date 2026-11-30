#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
GPU="${GPU:-0}"
ARM="${ARM:?Set ARM=product or edit}"
SHARD="${SHARD:?Set SHARD=0..5}"
if [[ "$ARM" != product && "$ARM" != edit ]] || [[ ! "$SHARD" =~ ^[0-5]$ ]]; then
  echo "Invalid arm/shard" >&2; exit 2
fi
PHASE=work/weighted_astar_paroutes_n5/simplified_confirm500_v1/phase41_branch_ablation_v1
OUT="$PHASE/$ARM/shard_${SHARD}_of_6"
mkdir -p "$OUT"
exec 9>"$OUT/execution.lock"
flock -n 9 || { echo "Phase-41 arm/shard already active" >&2; exit 3; }
CUDA_VISIBLE_DEVICES="$GPU" python -u experiments/weighted_astar_v1/run_phase41_branch_ablation.py \
  --manifest "$PHASE/freeze_manifest.json" --arm "$ARM" --shard "$SHARD" \
  2>&1 | tee -a "$OUT/run.log"
