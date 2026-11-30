#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

FULL_ROOT="work/weighted_astar_paroutes_n5/full_n5_final_v1"
OUT="$FULL_ROOT/phase38_integrity_full_n5_v1"

python experiments/weighted_astar_v1/prepare_phase38_integrity_full_n5.py \
  --full-root "$FULL_ROOT" \
  --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
  --model-manifest work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json \
  --output-dir "$OUT" \
  --num-shards 12

sha256sum "$OUT/freeze_manifest.json"
