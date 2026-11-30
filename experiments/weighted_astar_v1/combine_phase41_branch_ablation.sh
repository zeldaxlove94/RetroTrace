#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
python -u experiments/weighted_astar_v1/phase41_branch_ablation_protocol.py combine
PHASE=work/weighted_astar_paroutes_n5/simplified_confirm500_v1/phase41_branch_ablation_v1
sha256sum "$PHASE/paired_comparison.json" "$PHASE/per_target.jsonl"
