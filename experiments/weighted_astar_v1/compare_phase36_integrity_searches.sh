#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

BASE="work/weighted_astar_paroutes_n5/simplified_confirm500_v1"
PHASE36="$BASE/phase36_integrity_v1_6shards"

python -u experiments/weighted_astar_v1/compare_phase36_integrity_searches.py \
  --weighted "$PHASE36/weighted_astar/summary.json" \
  --retrostar "$PHASE36/baselines/retrostar/summary.json" \
  --mcts "$PHASE36/baselines/mcts/summary.json" \
  --meea "$PHASE36/baselines/meea/summary.json" \
  --output "$PHASE36/baselines/paired_comparison.json" \
  | tee "$PHASE36/baselines/paired_comparison.log"

sha256sum "$PHASE36/baselines/paired_comparison.json"
