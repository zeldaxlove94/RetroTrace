#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:?Set GPU index}"
SHARD="${SHARD:?Set SHARD index}"
NUM_SHARDS="${NUM_SHARDS:-6}"
if [[ "$NUM_SHARDS" -ne 6 || "$SHARD" -lt 0 || "$SHARD" -ge "$NUM_SHARDS" ]]; then
  echo "Phase 37 requires NUM_SHARDS=6 and SHARD=0..5" >&2
  exit 2
fi

BASE="work/weighted_astar_paroutes_n5/simplified_confirm500_v1"
PHASE="$BASE/phase37_integrity_fallback_v1"
MANIFEST="$PHASE/freeze_manifest.json"
PROTOCOL="experiments/weighted_astar_v1/phase37_integrity_fallback_protocol.py"
WRAPPER="experiments/weighted_astar_v1/run_phase37_integrity_fallback_wrapper.py"
STOCK="/home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt"
MODEL_MANIFEST="work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json"
SYNTH_ROOT="${SYNTH_ROOT:-/home/lyq/deepseek/syntheseus-v0.8.0}"

[[ -f "$MANIFEST" ]] || { echo "Missing $MANIFEST; run the freeze script first" >&2; exit 3; }

run_stage() {
  local stage="$1"
  local name probability_mode legacy_cache source_args
  if [[ "$stage" -eq 2 ]]; then
    name="retrostar_global"
    probability_mode="global_softmax"
    legacy_cache="$BASE/cache_original_learned_global"
    source_args=()
  elif [[ "$stage" -eq 3 ]]; then
    name="retrostar_branch_conditional"
    probability_mode="branch_conditional_max"
    local legacy_shard=$((SHARD % 2))
    legacy_cache="$BASE/simplified_cascade_v1/cache_retrostar_branch_conditional/shard_${legacy_shard}_of_2"
    source_args=(
      --source-summary "$PHASE/retrostar_global/shard_${SHARD}_of_${NUM_SHARDS}/locked_summary.json"
      --source-execution-manifest "$PHASE/retrostar_global/shard_${SHARD}_of_${NUM_SHARDS}/execution_manifest.json"
    )
  else
    echo "Invalid stage: $stage" >&2
    exit 2
  fi

  local out="$PHASE/$name/shard_${SHARD}_of_${NUM_SHARDS}"
  local input="$out/input_targets.jsonl"
  local execution="$out/execution_manifest.json"
  local raw="$out/raw_runner"
  local filtered_cache="$PHASE/cache/$name/shard_${SHARD}_of_${NUM_SHARDS}"
  local locked="$out/locked_summary.json"
  mkdir -p "$out" "$raw" "$filtered_cache" "$legacy_cache"

  python -u "$PROTOCOL" prepare \
    --stage "$stage" \
    --manifest "$MANIFEST" \
    --shard-index "$SHARD" \
    --num-shards "$NUM_SHARDS" \
    "${source_args[@]}" \
    --repo-root . \
    --output-targets "$input" \
    --output-manifest "$execution" \
    | tee -a "$out/protocol.log"

  local records
  records="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["input_targets"]["records"])' "$execution")"
  local raw_args=()
  if [[ "$records" -gt 0 ]]; then
    export PYTHONPATH="$SYNTH_ROOT:${PYTHONPATH:-}"
    export PHASE37_LEGACY_CACHE_DIR="$legacy_cache"
    CUDA_VISIBLE_DEVICES="$GPU" python -u "$WRAPPER" "stage${stage}" \
      --targets "$input" \
      --stock "$STOCK" \
      --manifest "$MODEL_MANIFEST" \
      --cache-dir "$filtered_cache" \
      --output-dir "$raw" \
      --device cuda:0 \
      --max-targets 100000 \
      --num-shards 1 \
      --shard-index 0 \
      --model-call-limit 100 \
      --time-limit-seconds 300 \
      --atom-threshold 0.85 \
      --candidates-per-branch 5 \
      --num-beams 5 \
      --max-input-length 1024 \
      --max-new-tokens 256 \
      --branch-mode dual \
      --probability-mode "$probability_mode" \
      --ranking-mode learned_reranker \
      --seed 42 \
      --claim-policy "$CLAIM_POLICY" \
      --cache-policy phase37_integrity_per_stage_per_shard_cache \
      2>&1 | tee -a "$out/run.log"
    raw_args=(--raw-summary "$raw/summary.json")
  fi

  python -u "$PROTOCOL" finalize \
    --manifest "$MANIFEST" \
    --execution-manifest "$execution" \
    "${raw_args[@]}" \
    --repo-root . \
    --output "$locked" \
    | tee -a "$out/protocol.log"
}

CLAIM_POLICY="PHASE37_INTEGRITY_CORRECTED_CONFIRMATORY500_FALLBACK"
run_stage 2
run_stage 3
echo "Phase 37 shard complete: GPU=$GPU shard=$SHARD/$NUM_SHARDS"
