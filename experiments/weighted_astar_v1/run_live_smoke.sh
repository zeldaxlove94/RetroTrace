#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

OUT="work/weighted_astar_v1_smoke"
MANIFEST="$OUT/model_manifest.json"
STOCK="/home/lyq/deepseek/mcts_search/stock_db_uspto.txt"
SOURCE="work/ord_retro_50k_closed_v2_model_inputs/validation.model.jsonl"
mkdir -p "$OUT"

python -m py_compile \
  experiments/weighted_astar_v1/freeze_manifest.py \
  experiments/weighted_astar_v1/single_step_expander.py \
  experiments/weighted_astar_v1/weighted_astar.py \
  experiments/weighted_astar_v1/run_weighted_astar.py \
  experiments/weighted_astar_v1/select_smoke_target.py \
  experiments/weighted_astar_v1/smoke_test_core.py \
  experiments/weighted_astar_v1/audit_smoke_result.py

python experiments/weighted_astar_v1/smoke_test_core.py \
  | tee "$OUT/core_smoke.log"

python experiments/weighted_astar_v1/select_smoke_target.py \
  --source "$SOURCE" \
  --stock "$STOCK" \
  --output "$OUT/target.json" \
  | tee "$OUT/select_target.log"

python experiments/weighted_astar_v1/freeze_manifest.py \
  --base-model /home/lyq/deepseek/DeepSeek-R1-Distill-Qwen-7B \
  --dgta-checkpoint work/dgta_retro_v2_typed_full_seed42/best.pt \
  --edit-adapter work/dgta_retro_v2_completion_full_e1/adapter \
  --product-adapter work/dgta_retro_v2_completion_product_only_full_e1/adapter \
  --reranker-checkpoint work/dgta_retro_reranker_v1/listwise_mlp_seed42/best.pt \
  --repo-root . \
  --output "$MANIFEST" \
  | tee "$OUT/freeze_manifest.log"

CUDA_VISIBLE_DEVICES="$GPU" python -u \
  experiments/weighted_astar_v1/run_weighted_astar.py \
  --target-file "$OUT/target.json" \
  --stock "$STOCK" \
  --stock-policy smoke_only \
  --manifest "$MANIFEST" \
  --cache-dir "$OUT/cache" \
  --output "$OUT/result.json" \
  --device cuda:0 \
  --weight 1.5 \
  --heuristic complexity \
  --max-expansions 20 \
  --max-model-calls 20 \
  --max-depth 6 \
  --time-limit-seconds 600 \
  2>&1 | tee "$OUT/search.log"

python experiments/weighted_astar_v1/audit_smoke_result.py \
  --result "$OUT/result.json" \
  --cache-dir "$OUT/cache" \
  --source "$SOURCE" \
  --stock "$STOCK" \
  --output "$OUT/audit.json" \
  | tee "$OUT/audit.log"
