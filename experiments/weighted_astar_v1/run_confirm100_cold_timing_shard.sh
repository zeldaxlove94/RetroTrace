#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:-0}"
SHARD="${SHARD:?Set SHARD=0 or SHARD=1}"
METHOD="${METHOD:?Set METHOD=weighted, meea, or mcts}"
NUM_SHARDS=2
BASE="work/weighted_astar_paroutes_n5/confirm100_cold_timing_v1"
TARGETS="$BASE/targets_shard_${SHARD}_of_${NUM_SHARDS}.jsonl"
STOCK="/home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt"
MANIFEST="work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json"
OUT="$BASE/$METHOD/shard_${SHARD}_of_${NUM_SHARDS}"
CACHE="$OUT/cache"
RAW="$OUT/raw_runner"
SYNTH_ROOT="${SYNTH_ROOT:-/home/lyq/deepseek/syntheseus-v0.8.0}"

if [[ "$SHARD" -lt 0 || "$SHARD" -ge "$NUM_SHARDS" ]]; then
  echo "SHARD must be 0 or 1" >&2
  exit 2
fi
if [[ "$METHOD" != "weighted" && "$METHOD" != "meea" && "$METHOD" != "mcts" ]]; then
  echo "METHOD must be weighted, meea, or mcts" >&2
  exit 2
fi
if [[ ! -f "$BASE/freeze_manifest.json" || ! -f "$TARGETS" ]]; then
  echo "Run prepare_confirm100_cold_timing.py before launching timing shards" >&2
  exit 2
fi

mkdir -p "$CACHE" "$RAW"
CACHE_FILES="$(find "$CACHE" -type f | wc -l)"
RESULT_FILES="$(find "$RAW/targets" -type f -name '*.json' 2>/dev/null | wc -l || true)"
if [[ "$RESULT_FILES" -eq 0 && "$CACHE_FILES" -ne 0 ]]; then
  echo "Refusing dirty cold start: $CACHE contains $CACHE_FILES files but no results exist" >&2
  exit 3
fi
if [[ "$RESULT_FILES" -eq 0 ]]; then
  cat > "$OUT/cold_start_marker.json" <<EOF
{
  "schema": "dgta-application-cold-start-marker-v1",
  "method": "$METHOD",
  "shard_index": $SHARD,
  "gpu": "$GPU",
  "initial_cache_files": $CACHE_FILES,
  "started_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "policy": "empty method-and-shard-isolated persistent cache; within-run memoization allowed"
}
EOF
fi

START_EPOCH="$(date +%s)"
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv,noheader \
  > "$OUT/nvidia_smi_before.csv" || true

if [[ "$METHOD" == "weighted" ]]; then
  CUDA_VISIBLE_DEVICES="$GPU" python -u \
    experiments/weighted_astar_v1/run_weighted_astar_pilot.py \
    --targets "$TARGETS" \
    --stock "$STOCK" \
    --manifest "$MANIFEST" \
    --cache-dir "$CACHE" \
    --output-dir "$RAW" \
    --claim-policy POST_HOC_PAROUTES_CONFIRMATORY_EVALUATION \
    --device cuda:0 \
    --max-targets 50 \
    --weight 1.5 \
    --heuristic complexity \
    --step-penalty 0.0 \
    --max-expansions 100 \
    --max-expansion-requests 100 \
    --time-limit-seconds 300 \
    --atom-threshold 0.85 \
    --candidates-per-branch 5 \
    --num-beams 5 \
    --max-input-length 1024 \
    --max-new-tokens 256 \
    --branch-mode dual \
    --probability-mode branch_balanced \
    --ranking-mode generator_score \
    --seed 42 \
    2>&1 | tee -a "$OUT/run.log"
elif [[ "$METHOD" == "meea" ]]; then
  CUDA_VISIBLE_DEVICES="$GPU" python -u \
    experiments/weighted_astar_v1/run_meea_shared_heuristic_pilot.py \
    --targets "$TARGETS" \
    --stock "$STOCK" \
    --manifest "$MANIFEST" \
    --cache-dir "$CACHE" \
    --output-dir "$RAW" \
    --claim-policy POST_HOC_PAIRED_MEEA_BASELINE_ON_FIXED_CONFIRMATORY500 \
    --cache-policy confirmatory_per_shard_persistent_cache \
    --device cuda:0 \
    --max-targets 50 \
    --simulations 100 \
    --cpuct 4.0 \
    --heuristic complexity \
    --step-penalty 0.0 \
    --max-expansions 100 \
    --max-expansion-requests 100 \
    --time-limit-seconds 300 \
    --atom-threshold 0.85 \
    --candidates-per-branch 5 \
    --num-beams 5 \
    --max-input-length 1024 \
    --max-new-tokens 256 \
    --seed 42 \
    2>&1 | tee -a "$OUT/run.log"
else
  export PYTHONPATH="$SYNTH_ROOT:${PYTHONPATH:-}"
  CUDA_VISIBLE_DEVICES="$GPU" python -u \
    experiments/weighted_astar_v1/run_syntheseus_mcts_pilot.py \
    --targets "$TARGETS" \
    --stock "$STOCK" \
    --manifest "$MANIFEST" \
    --cache-dir "$CACHE" \
    --output-dir "$RAW" \
    --device cuda:0 \
    --max-targets 50 \
    --model-call-limit 100 \
    --time-limit-seconds 300 \
    --branch-mode dual \
    --probability-mode branch_balanced \
    --ranking-mode generator_score \
    --policy-temperature 3.0 \
    --value-constant 0.5 \
    --bound-constant 100 \
    --stop-on-first-solution \
    --claim-policy POST_HOC_COLD_CACHE_TIMING_ON_FIXED_CONFIRMATORY100 \
    --seed 42 \
    2>&1 | tee -a "$OUT/run.log"
fi

END_EPOCH="$(date +%s)"
cat > "$OUT/invocation_wall_time.json" <<EOF
{
  "schema": "dgta-cold-timing-invocation-wall-v1",
  "method": "$METHOD",
  "shard_index": $SHARD,
  "start_epoch": $START_EPOCH,
  "end_epoch": $END_EPOCH,
  "wall_seconds": $((END_EPOCH - START_EPOCH))
}
EOF
echo "Completed method=$METHOD shard=$SHARD summary=$RAW/summary.json"
