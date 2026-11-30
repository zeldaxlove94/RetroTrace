#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:?Set GPU=0 or GPU=1}"
SHARD="${SHARD:?Set SHARD=0,1,2,3}"
NUM_SHARDS="${NUM_SHARDS:-4}"
if [[ "$NUM_SHARDS" -ne 4 || "$SHARD" -lt 0 || "$SHARD" -ge "$NUM_SHARDS" ]]; then
  echo "Phase 33 requires NUM_SHARDS=4 and SHARD=0/1/2/3" >&2
  exit 2
fi

BASE="work/weighted_astar_paroutes_n5/full_n5_final_v1"
PHASE="$BASE/phase33_fallback_v1"
MANIFEST="$PHASE/freeze_manifest.json"
PROTOCOL="experiments/weighted_astar_v1/full_n5_fallback_protocol.py"
RUNNER="experiments/weighted_astar_v1/run_syntheseus_retrostar_pilot.py"
STOCK="/home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt"
MODEL_MANIFEST="work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json"

run_stage() {
  local stage="$1"
  local name probability_mode source_args
  if [[ "$stage" -eq 2 ]]; then
    name="retrostar_global"
    probability_mode="global_softmax"
    source_args=()
  elif [[ "$stage" -eq 3 ]]; then
    name="retrostar_branch_conditional"
    probability_mode="branch_conditional_max"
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
  local cache="$PHASE/cache/$name/shard_${SHARD}_of_${NUM_SHARDS}"
  local locked="$out/locked_summary.json"
  mkdir -p "$out" "$raw" "$cache"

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
    PYTHONPATH="/home/lyq/deepseek/syntheseus-v0.8.0:${PYTHONPATH:-}" \
    CUDA_VISIBLE_DEVICES="$GPU" python -u "$RUNNER" \
      --targets "$input" \
      --stock "$STOCK" \
      --manifest "$MODEL_MANIFEST" \
      --cache-dir "$cache" \
      --output-dir "$raw" \
      --device cuda:0 \
      --max-targets 100000 \
      --model-call-limit 100 \
      --time-limit-seconds 300 \
      --branch-mode dual \
      --probability-mode "$probability_mode" \
      --ranking-mode learned_reranker \
      --seed 42 \
      --claim-policy STANDARD_PAROUTES_N5_FINAL_FALLBACK_EVALUATION \
      --cache-policy confirmatory_per_shard_persistent_cache \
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

run_stage 2
run_stage 3
echo "Phase 33 shard complete: GPU=$GPU shard=$SHARD/$NUM_SHARDS"

