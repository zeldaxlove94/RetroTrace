#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

BASE="work/weighted_astar_paroutes_n5/full_n5_final_v1"
STAGE1="$BASE/phase38_integrity_full_n5_v1"
PHASE="$BASE/phase39_integrity_fallback_v1"
MODEL="work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json"
mkdir -p "$PHASE/legacy_raw_union"

GLOBAL_ARGS=()
BRANCH_ARGS=()
for shard in 0 1 2 3; do
  GLOBAL_ARGS+=(--source-root "$BASE/phase33_fallback_v1/cache/retrostar_global/shard_${shard}_of_4")
  BRANCH_ARGS+=(--source-root "$BASE/phase33_fallback_v1/cache/retrostar_branch_conditional/shard_${shard}_of_4")
done

python -u experiments/weighted_astar_v1/prepare_phase39_legacy_cache_union.py \
  --stage 2 \
  --model-manifest "$MODEL" \
  "${GLOBAL_ARGS[@]}" \
  --output-root "$PHASE/legacy_raw_union/retrostar_global" \
  --output-manifest "$PHASE/legacy_raw_union/retrostar_global_manifest.json"

python -u experiments/weighted_astar_v1/prepare_phase39_legacy_cache_union.py \
  --stage 3 \
  --model-manifest "$MODEL" \
  "${BRANCH_ARGS[@]}" \
  --output-root "$PHASE/legacy_raw_union/retrostar_branch_conditional" \
  --output-manifest "$PHASE/legacy_raw_union/retrostar_branch_conditional_manifest.json"

python -u experiments/weighted_astar_v1/phase39_integrity_full_n5_fallback_protocol.py freeze \
  --stage1-summary "$STAGE1/summary.json" \
  --stage1-per-target "$STAGE1/per_target.jsonl" \
  --targets "$BASE/targets.jsonl" \
  --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
  --model-manifest "$MODEL" \
  --stage2-union-manifest "$PHASE/legacy_raw_union/retrostar_global_manifest.json" \
  --stage3-union-manifest "$PHASE/legacy_raw_union/retrostar_branch_conditional_manifest.json" \
  --expected-stage1-sha256 b322cb433f5d28dc1dc7e4ebe8ca42a4cda3815916aafa33936ed81517abf85b \
  --expected-stage1-per-target-sha256 1654de52988ebaa429d600774327a5ac5bfd674942257fe9e4bc708360016aaa \
  --expected-records 10000 \
  --expected-successes 6851 \
  --expected-failures 3149 \
  --num-shards 12 \
  --repo-root . \
  --output-dir "$PHASE" \
  | tee "$PHASE/freeze.log"

sha256sum \
  "$PHASE/freeze_manifest.json" \
  "$PHASE/stage1_failure_targets.jsonl" \
  "$PHASE/legacy_raw_union/retrostar_global_manifest.json" \
  "$PHASE/legacy_raw_union/retrostar_branch_conditional_manifest.json"
