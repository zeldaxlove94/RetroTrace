#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PARENT="work/weighted_astar_paroutes_n5/locked_eval_v1"
OUT="work/weighted_astar_paroutes_n5/confirmatory500_v1"
mkdir -p "$OUT"

python -u experiments/weighted_astar_v1/freeze_paroutes_confirmatory500.py \
  --parent-lock "$PARENT/lock_manifest.json" \
  --parent-locked-targets "$PARENT/locked_targets.jsonl" \
  --expected-parent-lock-sha256 ab327e99faa7fa7c90447f41e3ec3e2a2df7b48602ed0474153bb05147d4ec98 \
  --output-dir "$OUT" \
  2>&1 | tee "$OUT/freeze.log"
