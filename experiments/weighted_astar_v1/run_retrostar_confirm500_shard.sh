#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:?Set GPU=0 or GPU=1}"
SHARD="${SHARD:?Set SHARD=0 or SHARD=1}"
NUM_SHARDS=2
SYNTH_ROOT="${SYNTH_ROOT:-/home/lyq/deepseek/syntheseus-v0.8.0}"
BASE="work/weighted_astar_paroutes_n5/simplified_confirm500_v1"
ROOT_OUT="$BASE/retrostar_single_stage_v1"
OUT="$ROOT_OUT/shard_${SHARD}_of_${NUM_SHARDS}"
MANIFEST="$ROOT_OUT/protocol_manifest.json"

if [[ "$SHARD" -lt 0 || "$SHARD" -ge "$NUM_SHARDS" ]]; then
  echo "SHARD must be 0 or 1" >&2
  exit 2
fi
if [[ ! -f "$MANIFEST" ]]; then
  echo "Missing $MANIFEST; run run_freeze_retrostar_confirm500.sh first" >&2
  exit 3
fi

export PYTHONPATH="$SYNTH_ROOT:${PYTHONPATH:-}"
mkdir -p "$OUT/raw_runner" "$OUT/cache"

CUDA_VISIBLE_DEVICES="$GPU" python -u \
  experiments/weighted_astar_v1/run_syntheseus_retrostar_pilot.py \
  --targets "$BASE/targets.jsonl" \
  --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
  --manifest work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json \
  --cache-dir "$OUT/cache" \
  --output-dir "$OUT/raw_runner" \
  --device cuda:0 \
  --max-targets 250 \
  --num-shards "$NUM_SHARDS" \
  --shard-index "$SHARD" \
  --model-call-limit 100 \
  --time-limit-seconds 300 \
  --atom-threshold 0.85 \
  --candidates-per-branch 5 \
  --num-beams 5 \
  --max-input-length 1024 \
  --max-new-tokens 256 \
  --branch-mode dual \
  --probability-mode branch_balanced \
  --ranking-mode generator_score \
  --claim-policy POST_HOC_PAIRED_RETROSTAR_BASELINE_ON_FIXED_CONFIRMATORY500 \
  --cache-policy confirmatory_per_shard_persistent_cache \
  --seed 42 \
  2>&1 | tee -a "$OUT/run.log"

echo "Retro*-0 Confirmatory-500 shard complete: $OUT/raw_runner/summary.json"
