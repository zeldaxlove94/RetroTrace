#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:-0}"
MODE="${MODE:-original}"
case "$MODE" in
  original)
    NAME="original_learned_global"
    RANKING="learned_reranker"
    PROBABILITY="global_softmax"
    ;;
  simplified)
    NAME="simplified_generator_balanced"
    RANKING="generator_score"
    PROBABILITY="branch_balanced"
    ;;
  *)
    echo "MODE must be original or simplified" >&2
    exit 2
    ;;
esac

BASE="work/weighted_astar_paroutes_n5/simplified_confirm500_v1"
OUT="$BASE/$NAME"
CACHE="$BASE/cache_$NAME"
mkdir -p "$OUT/raw_runner" "$CACHE"

CUDA_VISIBLE_DEVICES="$GPU" python -u \
  experiments/weighted_astar_v1/run_weighted_astar_pilot.py \
  --targets "$BASE/targets.jsonl" \
  --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
  --manifest work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json \
  --cache-dir "$CACHE" \
  --output-dir "$OUT/raw_runner" \
  --claim-policy POST_HOC_PAROUTES_CONFIRMATORY_EVALUATION \
  --device cuda:0 \
  --max-targets 500 \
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
  --probability-mode "$PROBABILITY" \
  --ranking-mode "$RANKING" \
  --seed 42 \
  2>&1 | tee "$OUT/run.log"

python -u experiments/weighted_astar_v1/simplified_policy_confirm_protocol.py finalize \
  --manifest "$BASE/manifest.json" \
  --targets "$BASE/targets.jsonl" \
  --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
  --model-manifest work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json \
  --raw-summary "$OUT/raw_runner/summary.json" \
  --mode "$NAME" \
  --repo-root . \
  --output "$OUT/locked_summary.json" \
  | tee "$OUT/finalize.log"
