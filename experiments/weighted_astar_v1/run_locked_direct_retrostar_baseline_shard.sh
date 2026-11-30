#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:-0}"
SHARD="${SHARD:-0}"
NUM_SHARDS="${NUM_SHARDS:-2}"
MODE="${MODE:-global}"
BASE="work/weighted_astar_paroutes_n5/locked_eval_v1"
LOCK="$BASE/lock_manifest.json"
TARGETS="$BASE/locked_targets.jsonl"
STOCK="/home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt"
MODEL_MANIFEST="work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json"
PROTOCOL="experiments/weighted_astar_v1/direct_retrostar_baseline_protocol.py"
FALLBACK_PROTOCOL="experiments/weighted_astar_v1/locked_fallback_protocol.py"
WRAPPER="experiments/weighted_astar_v1/run_locked_direct_retrostar_baseline_shard.sh"
RUNNER="experiments/weighted_astar_v1/run_syntheseus_retrostar_pilot.py"

if [[ "$NUM_SHARDS" -ne 2 || "$SHARD" -lt 0 || "$SHARD" -ge "$NUM_SHARDS" ]]; then
  echo "Locked Pilot-500 direct baseline requires NUM_SHARDS=2 and SHARD=0/1" >&2
  exit 2
fi

STAGE1="$BASE/weighted_astar/shard_${SHARD}_of_${NUM_SHARDS}/summary.json"
STAGE2_DIR="$BASE/retrostar_global/shard_${SHARD}_of_${NUM_SHARDS}"
STAGE3_DIR="$BASE/retrostar_branch_conditional/shard_${SHARD}_of_${NUM_SHARDS}"
ROOT_OUT="$BASE/direct_retrostar_baseline"
GLOBAL_OUT="$ROOT_OUT/global_missing/shard_${SHARD}_of_${NUM_SHARDS}"
DIRECT_GLOBAL="$ROOT_OUT/direct_global/shard_${SHARD}_of_${NUM_SHARDS}/locked_summary.json"
COND_OUT="$ROOT_OUT/conditional_missing/shard_${SHARD}_of_${NUM_SHARDS}"

if [[ "$SHARD" -eq 0 ]]; then
  STAGE1_SHA="69cebfb8fd72a41659f21cda2a934d9e1499ce0283c61ad57af6b5057bcb9954"
  STAGE2_SHA="31fcd8bf38e8d8f3dd04b0f6faca83e16fc790bd00ce9c60f7b53ab1b7e87494"
  STAGE3_SHA="8f72d96daacd484135d78b7cddd4e217322248c967b33a9e777d472088a59a22"
  EXPECTED_GLOBAL_MISSING=171
else
  STAGE1_SHA="fe05a49bcf81d2fbdeceb5bafbeb629c423eca34c6da0d750fae124ef0e03e55"
  STAGE2_SHA="2c2feabb4779d7008953157076c38dea4a910e9a9c93a02833e9079e809b5a1b"
  STAGE3_SHA="cfb424df23273e1e9be3bc3ebcc12cdd442dfae411ef1bf050b2d327a2b9443d"
  EXPECTED_GLOBAL_MISSING=155
fi

run_frozen_runner() {
  local input="$1"
  local cache="$2"
  local output="$3"
  local probability="$4"
  mkdir -p "$output" "$cache"
  PYTHONPATH="/home/lyq/deepseek/syntheseus-v0.8.0:${PYTHONPATH:-}" \
  CUDA_VISIBLE_DEVICES="$GPU" python -u "$RUNNER" \
    --targets "$input" \
    --stock "$STOCK" \
    --manifest "$MODEL_MANIFEST" \
    --cache-dir "$cache" \
    --output-dir "$output" \
    --device cuda:0 \
    --max-targets 100000 \
    --model-call-limit 100 \
    --time-limit-seconds 300 \
    --branch-mode dual \
    --probability-mode "$probability" \
    --seed 42
}

finalize_or_empty() {
  local manifest="$1"
  local raw_summary="$2"
  local output="$3"
  local records
  records="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["input_targets"]["records"])' "$manifest")"
  if [[ "$records" -eq 0 ]]; then
    python -u "$FALLBACK_PROTOCOL" finalize-empty \
      --execution-manifest "$manifest" \
      --output "$output"
  else
    python -u "$FALLBACK_PROTOCOL" finalize \
      --execution-manifest "$manifest" \
      --raw-summary "$raw_summary" \
      --output "$output"
  fi
}

if [[ "$MODE" == "global" ]]; then
  mkdir -p "$GLOBAL_OUT/raw_runner" "$(dirname "$DIRECT_GLOBAL")"
  python -u "$PROTOCOL" prepare-global \
    --lock-manifest "$LOCK" \
    --locked-targets "$TARGETS" \
    --wrapper "$WRAPPER" \
    --stage1-summary "$STAGE1" \
    --expected-stage1-sha256 "$STAGE1_SHA" \
    --expected-parent-records 250 \
    --expected-records "$EXPECTED_GLOBAL_MISSING" \
    --output-targets "$GLOBAL_OUT/input_targets.jsonl" \
    --output-manifest "$GLOBAL_OUT/execution_manifest.json" \
    | tee -a "$GLOBAL_OUT/protocol.log"

  records="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["input_targets"]["records"])' "$GLOBAL_OUT/execution_manifest.json")"
  if [[ "$records" -gt 0 ]]; then
    run_frozen_runner \
      "$GLOBAL_OUT/input_targets.jsonl" \
      "$BASE/cache_weighted_astar/shard_${SHARD}_of_${NUM_SHARDS}" \
      "$GLOBAL_OUT/raw_runner" \
      global_softmax \
      2>&1 | tee -a "$GLOBAL_OUT/run.log"
  fi

  finalize_or_empty \
    "$GLOBAL_OUT/execution_manifest.json" \
    "$GLOBAL_OUT/raw_runner/summary.json" \
    "$GLOBAL_OUT/locked_summary.json" \
    | tee -a "$GLOBAL_OUT/protocol.log"

  python -u "$PROTOCOL" merge-global \
    --stage1-summary "$STAGE1" \
    --existing-execution-manifest "$STAGE2_DIR/execution_manifest.json" \
    --existing-summary "$STAGE2_DIR/locked_summary.json" \
    --expected-existing-sha256 "$STAGE2_SHA" \
    --missing-execution-manifest "$GLOBAL_OUT/execution_manifest.json" \
    --missing-summary "$GLOBAL_OUT/locked_summary.json" \
    --output "$DIRECT_GLOBAL" \
    | tee -a "$GLOBAL_OUT/protocol.log"

elif [[ "$MODE" == "conditional" ]]; then
  mkdir -p "$COND_OUT/raw_runner" "$ROOT_OUT/final_shards"
  python -u "$PROTOCOL" prepare-conditional \
    --lock-manifest "$LOCK" \
    --locked-targets "$TARGETS" \
    --wrapper "$WRAPPER" \
    --stage1-summary "$STAGE1" \
    --direct-global-summary "$DIRECT_GLOBAL" \
    --existing-conditional-execution-manifest "$STAGE3_DIR/execution_manifest.json" \
    --existing-conditional-summary "$STAGE3_DIR/locked_summary.json" \
    --expected-existing-conditional-sha256 "$STAGE3_SHA" \
    --output-targets "$COND_OUT/input_targets.jsonl" \
    --output-manifest "$COND_OUT/execution_manifest.json" \
    | tee -a "$COND_OUT/protocol.log"

  records="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["input_targets"]["records"])' "$COND_OUT/execution_manifest.json")"
  if [[ "$records" -gt 0 ]]; then
    run_frozen_runner \
      "$COND_OUT/input_targets.jsonl" \
      "$BASE/cache_retrostar_branch_conditional/shard_${SHARD}_of_${NUM_SHARDS}" \
      "$COND_OUT/raw_runner" \
      branch_conditional_max \
      2>&1 | tee -a "$COND_OUT/run.log"
  fi

  finalize_or_empty \
    "$COND_OUT/execution_manifest.json" \
    "$COND_OUT/raw_runner/summary.json" \
    "$COND_OUT/locked_summary.json" \
    | tee -a "$COND_OUT/protocol.log"

  python -u "$PROTOCOL" merge-final-shard \
    --direct-global-summary "$DIRECT_GLOBAL" \
    --existing-conditional-execution-manifest "$STAGE3_DIR/execution_manifest.json" \
    --existing-conditional-summary "$STAGE3_DIR/locked_summary.json" \
    --expected-existing-conditional-sha256 "$STAGE3_SHA" \
    --missing-conditional-execution-manifest "$COND_OUT/execution_manifest.json" \
    --missing-conditional-summary "$COND_OUT/locked_summary.json" \
    --output "$ROOT_OUT/final_shards/shard_${SHARD}_of_${NUM_SHARDS}.json" \
    | tee -a "$COND_OUT/protocol.log"
else
  echo "MODE must be global or conditional" >&2
  exit 2
fi

