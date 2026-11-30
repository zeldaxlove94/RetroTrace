#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

METHOD="${METHOD:?Set METHOD=meea, retrostar, or mcts}"
GPU="${GPU:-0}"
SHARD="${SHARD:?Set SHARD index}"
NUM_SHARDS="${NUM_SHARDS:-6}"
SYNTH_ROOT="${SYNTH_ROOT:-/home/lyq/deepseek/syntheseus-v0.8.0}"
BASE="work/weighted_astar_paroutes_n5/simplified_confirm500_v1"
PHASE36="$BASE/phase36_integrity_v1_${NUM_SHARDS}shards"
OUT="$PHASE36/baselines/$METHOD/shard_${SHARD}_of_${NUM_SHARDS}"
FILTERED_CACHE="$PHASE36/cache/shard_${SHARD}_of_${NUM_SHARDS}"
LEGACY_CACHE="$BASE/cache_simplified_generator_balanced"

if [[ "$METHOD" != "meea" && "$METHOD" != "retrostar" && "$METHOD" != "mcts" ]]; then
  echo "METHOD must be meea, retrostar, or mcts" >&2
  exit 2
fi
if [[ "$SHARD" -lt 0 || "$SHARD" -ge "$NUM_SHARDS" ]]; then
  echo "SHARD must be in [0, NUM_SHARDS)" >&2
  exit 2
fi
[[ -f "$BASE/targets.jsonl" ]] || { echo "Missing Confirmatory-500 targets" >&2; exit 2; }
[[ -d "$FILTERED_CACHE" ]] || { echo "Missing Phase-36 filtered cache: $FILTERED_CACHE" >&2; exit 2; }
[[ -d "$LEGACY_CACHE" ]] || { echo "Missing legacy cache: $LEGACY_CACHE" >&2; exit 2; }

export PYTHONPATH="$SYNTH_ROOT:${PYTHONPATH:-}"
export PHASE36_LEGACY_CACHE_DIR="$LEGACY_CACHE"
mkdir -p "$OUT"

COMMON=(
  --targets "$BASE/targets.jsonl"
  --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt
  --manifest work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json
  --cache-dir "$FILTERED_CACHE"
  --output-dir "$OUT/raw_runner"
  --device cuda:0
  --max-targets 500
  --num-shards "$NUM_SHARDS"
  --shard-index "$SHARD"
  --time-limit-seconds 300
  --atom-threshold 0.85
  --candidates-per-branch 5
  --num-beams 5
  --seed 42
)

case "$METHOD" in
  meea)
    EXTRA=(
      --claim-policy POST_HOC_PAIRED_MEEA_BASELINE_ON_FIXED_CONFIRMATORY500
      --cache-policy confirmatory_per_shard_persistent_cache
      --simulations 100
      --cpuct 4.0
      --heuristic complexity
      --step-penalty 0.0
      --max-expansions 100
      --max-expansion-requests 100
    )
    ;;
  retrostar)
    EXTRA=(
      --model-call-limit 100
      --max-input-length 1024
      --max-new-tokens 256
      --branch-mode dual
      --probability-mode branch_balanced
      --ranking-mode generator_score
      --claim-policy POST_HOC_PAIRED_RETROSTAR_BASELINE_ON_FIXED_CONFIRMATORY500
      --cache-policy confirmatory_per_shard_persistent_cache
    )
    ;;
  mcts)
    EXTRA=(
      --model-call-limit 100
      --max-input-length 1024
      --max-new-tokens 256
      --branch-mode dual
      --probability-mode branch_balanced
      --ranking-mode generator_score
      --policy-temperature 3.0
      --value-constant 0.5
      --bound-constant 100
      --stop-on-first-solution
      --claim-policy PAROUTES_FIXED_CONFIRMATORY500_MCTS_BASELINE
    )
    ;;
esac

CUDA_VISIBLE_DEVICES="$GPU" python -u \
  experiments/weighted_astar_v1/run_integrity_search_wrapper.py "$METHOD" \
  "${COMMON[@]}" "${EXTRA[@]}" \
  2>&1 | tee -a "$OUT/run.log"
