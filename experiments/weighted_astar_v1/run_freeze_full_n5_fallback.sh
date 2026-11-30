#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

BASE="work/weighted_astar_paroutes_n5/full_n5_final_v1"
OUT="$BASE/phase33_fallback_v1"
mkdir -p "$OUT"

python -u experiments/weighted_astar_v1/full_n5_fallback_protocol.py freeze \
  --full-freeze-manifest "$BASE/freeze_manifest.json" \
  --stage1-summary "$BASE/stage1_summary.json" \
  --stage1-per-target "$BASE/stage1_per_target.jsonl" \
  --expected-full-freeze-sha256 e900127184f2b1cbd1717fa3e8bab9c4edb1a0a9ce9d732b87d2ea6a1e4b6871 \
  --expected-stage1-summary-sha256 7b4972a20cace2b7195ed5d660401f536567b49933123dd131f4671b6de96b05 \
  --expected-stage1-per-target-sha256 faa402cc62107b2ac65bb2c6d34d219db813e1aea1df58295f51e09b1416d0de \
  --expected-records 10000 \
  --expected-stage1-successes 8400 \
  --expected-failures 1600 \
  --num-shards 4 \
  --repo-root . \
  --output-dir "$OUT" \
  | tee "$OUT/freeze.log"

