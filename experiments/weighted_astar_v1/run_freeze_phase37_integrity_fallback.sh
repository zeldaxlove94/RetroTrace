#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

BASE="work/weighted_astar_paroutes_n5/simplified_confirm500_v1"
PHASE="$BASE/phase37_integrity_fallback_v1"
mkdir -p "$PHASE"

python -u experiments/weighted_astar_v1/phase37_integrity_fallback_protocol.py freeze \
  --stage1-summary "$BASE/phase36_integrity_v1_6shards/weighted_astar/summary.json" \
  --targets "$BASE/targets.jsonl" \
  --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
  --model-manifest work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json \
  --expected-stage1-sha256 c30ecc880473f6f4bc3617c622eda0c0e6c875e237177d8c8cb3d5ad71c3a375 \
  --expected-records 500 \
  --expected-successes 296 \
  --expected-failures 204 \
  --num-shards 6 \
  --repo-root . \
  --output-dir "$PHASE" \
  | tee "$PHASE/freeze.log"

sha256sum "$PHASE/freeze_manifest.json" "$PHASE/stage1_failure_targets.jsonl"
