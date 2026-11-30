#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
GPU="${GPU:-0}"
PHASE="work/weighted_astar_chembl1000_v1/phase40_integrity_v1"
mkdir -p "$PHASE/smoke"
CUDA_VISIBLE_DEVICES="$GPU" python -u experiments/weighted_astar_v1/run_phase40_integrity_chembl_wrapper.py \
  --freeze-manifest "$PHASE/freeze_manifest.json" --role smoke \
  2>&1 | tee -a "$PHASE/smoke/run.log"
