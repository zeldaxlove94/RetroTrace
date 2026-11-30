#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$HOME/deepseek/DGTA_NG}"
TARGETS_PKL="${TARGETS_PKL:-$ROOT_DIR/work/weighted_astar_chembl1000_v1/downloads/chembl_1000.pkl}"
STOCK_CSV="${STOCK_CSV:-$ROOT_DIR/work/weighted_astar_chembl1000_v1/assets/origin_dict.csv}"
TRAINING_PRODUCTS="${TRAINING_PRODUCTS:-$ROOT_DIR/work/ord_retro_50k_closed_v2_model_inputs/train.model.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT_DIR/work/weighted_astar_chembl1000_v1/frozen_assets}"

cd "$ROOT_DIR"
mkdir -p "$OUTPUT_DIR"

for required in "$TARGETS_PKL" "$STOCK_CSV" "$TRAINING_PRODUCTS"; do
  if [[ ! -f "$required" ]]; then
    echo "Missing required asset: $required" >&2
    exit 2
  fi
done

python -u experiments/weighted_astar_v1/audit_phase34_chembl_assets.py \
  --targets-pkl "$TARGETS_PKL" \
  --stock-csv "$STOCK_CSV" \
  --training-products "$TRAINING_PRODUCTS" \
  --output-dir "$OUTPUT_DIR" \
  | tee "$OUTPUT_DIR/assets_audit.log"

