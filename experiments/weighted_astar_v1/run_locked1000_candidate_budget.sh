#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:-0}"
MODE="${MODE:-product}"
if [[ "$MODE" != "product" && "$MODE" != "edit" ]]; then
  echo "MODE must be product or edit" >&2
  exit 2
fi

P14="work/weighted_astar_paroutes_n5/locked1000_branch_ablation_v1"
BASE="work/weighted_astar_paroutes_n5/locked1000_candidate_budget_v1"
OUT="$BASE/${MODE}_10"
CACHE="$BASE/cache_${MODE}_10"
mkdir -p "$OUT/raw_runner" "$CACHE"

CUDA_VISIBLE_DEVICES="$GPU" python -u \
  experiments/weighted_astar_v1/run_weighted_astar_pilot.py \
  --targets "$P14/targets.jsonl" \
  --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
  --manifest work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json \
  --cache-dir "$CACHE" \
  --output-dir "$OUT/raw_runner" \
  --device cuda:0 \
  --max-targets 200 \
  --weight 1.5 \
  --heuristic complexity \
  --step-penalty 0.0 \
  --max-expansions 100 \
  --max-expansion-requests 100 \
  --time-limit-seconds 300 \
  --atom-threshold 0.85 \
  --candidates-per-branch 10 \
  --num-beams 10 \
  --max-input-length 1024 \
  --max-new-tokens 256 \
  --branch-mode "$MODE" \
  --probability-mode global_softmax \
  --seed 42 \
  2>&1 | tee "$OUT/run.log"

python -u experiments/weighted_astar_v1/locked1000_candidate_budget_protocol.py finalize \
  --manifest "$BASE/manifest.json" \
  --targets "$P14/targets.jsonl" \
  --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
  --model-manifest work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json \
  --raw-summary "$OUT/raw_runner/summary.json" \
  --branch-mode "$MODE" \
  --repo-root . \
  --output "$OUT/locked_summary.json" \
  | tee "$OUT/finalize.log"
