#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

BASE="work/weighted_astar_paroutes_n5/full_n5_final_v1/phase33_fallback_v1"
ARGS=()
for shard in 0 1 2 3; do
  ARGS+=(--stage2-summary "$BASE/retrostar_global/shard_${shard}_of_4/locked_summary.json")
done
for shard in 0 1 2 3; do
  ARGS+=(--stage3-summary "$BASE/retrostar_branch_conditional/shard_${shard}_of_4/locked_summary.json")
done

python -u experiments/weighted_astar_v1/full_n5_fallback_protocol.py combine \
  --manifest "$BASE/freeze_manifest.json" \
  "${ARGS[@]}" \
  --repo-root . \
  --output "$BASE/summary.json" \
  --per-target "$BASE/per_target.jsonl" \
  | tee "$BASE/combine.log"

sha256sum "$BASE/summary.json" "$BASE/per_target.jsonl"

