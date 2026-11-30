#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
python -u experiments/weighted_astar_v1/phase40_integrity_chembl_protocol.py combine
sha256sum work/weighted_astar_chembl1000_v1/phase40_integrity_v1/summary.json \
  work/weighted_astar_chembl1000_v1/phase40_integrity_v1/per_target.jsonl
