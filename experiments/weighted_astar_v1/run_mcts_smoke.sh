#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU="${GPU:-0}"
SYNTH_ROOT="${SYNTH_ROOT:-/home/lyq/deepseek/syntheseus-v0.8.0}"
BASE="work/weighted_astar_paroutes_n5"
OUT="$BASE/mcts_smoke_v1"
RUNNER="experiments/weighted_astar_v1/run_syntheseus_mcts_pilot.py"

export PYTHONPATH="$SYNTH_ROOT:${PYTHONPATH:-}"

python -m py_compile \
  "$RUNNER" \
  experiments/weighted_astar_v1/syntheseus_adapter.py \
  experiments/weighted_astar_v1/smoke_test_syntheseus_adapter.py \
  experiments/weighted_astar_v1/smoke_test_syntheseus_mcts.py

python experiments/weighted_astar_v1/smoke_test_syntheseus_adapter.py
python experiments/weighted_astar_v1/smoke_test_syntheseus_mcts.py

mkdir -p "$OUT/raw_runner" "$OUT/cache"
CUDA_VISIBLE_DEVICES="$GPU" python -u "$RUNNER" \
  --targets "$BASE/dev_targets.jsonl" \
  --target-id paroutes-n5-04927 \
  --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
  --manifest "$BASE/model_manifest_ablation_v1.json" \
  --cache-dir "$OUT/cache" \
  --output-dir "$OUT/raw_runner" \
  --device cuda:0 \
  --max-targets 1 \
  --model-call-limit 10 \
  --time-limit-seconds 120 \
  --branch-mode dual \
  --probability-mode branch_balanced \
  --ranking-mode generator_score \
  --policy-temperature 3.0 \
  --value-constant 0.5 \
  --bound-constant 100 \
  --seed 42 \
  2>&1 | tee "$OUT/run.log"

echo "MCTS smoke complete: $OUT/raw_runner/summary.json"
