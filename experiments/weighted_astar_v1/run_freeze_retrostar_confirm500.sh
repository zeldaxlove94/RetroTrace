#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

BASE="work/weighted_astar_paroutes_n5/simplified_confirm500_v1"
OUT="$BASE/retrostar_single_stage_v1"
mkdir -p "$OUT"

python -u experiments/weighted_astar_v1/retrostar_confirm500_protocol.py freeze \
  --source-manifest "$BASE/manifest.json" \
  --targets "$BASE/targets.jsonl" \
  --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
  --model-manifest work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json \
  --repo-root . \
  --output "$OUT/protocol_manifest.json" \
  | tee "$OUT/freeze.log"

echo "Frozen Retro*-0 Confirmatory-500 protocol: $OUT/protocol_manifest.json"
