#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

METHOD="${METHOD:?Set METHOD=mcts or METHOD=meea}"
GPU="${GPU:-0}"
SEEDS="${SEEDS:-7 2026}"
NUM_SHARDS=2
BASE="work/weighted_astar_paroutes_n5"
PHASE="$BASE/stochastic_dev50_v1"
SYNTH_ROOT="${SYNTH_ROOT:-/home/lyq/deepseek/syntheseus-v0.8.0}"

for SEED in $SEEDS; do
  if [[ ! "$SEED" =~ ^[0-9]+$ ]] || [[ "$SEED" -eq 42 ]]; then
    echo "SEEDS must contain integer seeds other than the existing seed 42" >&2
    exit 2
  fi
  for SHARD in 0 1; do
    OUT="$PHASE/$METHOD/seed_${SEED}/shard_${SHARD}_of_${NUM_SHARDS}"
    mkdir -p "$OUT/cache"
    if [[ "$METHOD" == "mcts" ]]; then
      export PYTHONPATH="$SYNTH_ROOT:${PYTHONPATH:-}"
      mkdir -p "$OUT/raw_runner"
      CUDA_VISIBLE_DEVICES="$GPU" python -u \
        experiments/weighted_astar_v1/run_syntheseus_mcts_pilot.py \
        --targets "$BASE/dev_targets.jsonl" \
        --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
        --manifest "$BASE/model_manifest_ablation_v1.json" \
        --cache-dir "$OUT/cache" \
        --output-dir "$OUT/raw_runner" \
        --device cuda:0 \
        --max-targets 25 \
        --shard-index "$SHARD" \
        --num-shards "$NUM_SHARDS" \
        --model-call-limit 100 \
        --time-limit-seconds 300 \
        --branch-mode dual \
        --probability-mode branch_balanced \
        --ranking-mode generator_score \
        --policy-temperature 3.0 \
        --value-constant 0.5 \
        --bound-constant 100 \
        --stop-on-first-solution \
        --claim-policy PAROUTES_DEV50_STOCHASTIC_STABILITY_MCTS \
        --seed "$SEED" \
        2>&1 | tee -a "$OUT/run.log"
    elif [[ "$METHOD" == "meea" ]]; then
      CUDA_VISIBLE_DEVICES="$GPU" python -u \
        experiments/weighted_astar_v1/run_meea_shared_heuristic_pilot.py \
        --targets "$BASE/dev_targets.jsonl" \
        --stock /home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt \
        --manifest "$BASE/model_manifest_ablation_v1.json" \
        --cache-dir "$OUT/cache" \
        --output-dir "$OUT" \
        --device cuda:0 \
        --max-targets 50 \
        --num-shards "$NUM_SHARDS" \
        --shard-index "$SHARD" \
        --simulations 100 \
        --cpuct 4.0 \
        --heuristic complexity \
        --step-penalty 0.0 \
        --max-expansions 100 \
        --max-expansion-requests 100 \
        --time-limit-seconds 300 \
        --atom-threshold 0.85 \
        --candidates-per-branch 5 \
        --num-beams 5 \
        --claim-policy PAROUTES_DEVELOPMENT_PILOT_ONLY \
        --seed "$SEED" \
        2>&1 | tee -a "$OUT/run.log"
    else
      echo "METHOD must be mcts or meea" >&2
      exit 2
    fi
  done

  SEED_OUT="$PHASE/$METHOD/seed_${SEED}"
  if [[ "$METHOD" == "mcts" ]]; then
    python -u experiments/weighted_astar_v1/combine_mcts_dev50.py \
      --targets "$BASE/dev_targets.jsonl" \
      --summary "$SEED_OUT/shard_0_of_2/raw_runner/summary.json" \
      --summary "$SEED_OUT/shard_1_of_2/raw_runner/summary.json" \
      --require-stop-on-first-solution \
      --expected-claim-policy PAROUTES_DEV50_STOCHASTIC_STABILITY_MCTS \
      --output-schema dgta-syntheseus-mcts-dev50-stochastic-seed-v1 \
      --output "$SEED_OUT/summary.json" \
      | tee "$SEED_OUT/combine.log"
  else
    python -u experiments/weighted_astar_v1/combine_meea_shared_dev50.py \
      --targets "$BASE/dev_targets.jsonl" \
      --summary "$SEED_OUT/shard_0_of_2/summary.json" \
      --summary "$SEED_OUT/shard_1_of_2/summary.json" \
      --expected-claim-policy PAROUTES_DEVELOPMENT_PILOT_ONLY \
      --expected-seed "$SEED" \
      --output-schema dgta-meea-shared-heuristic-dev50-stochastic-seed-v1 \
      --output "$SEED_OUT/summary.json" \
      | tee "$SEED_OUT/combine.log"
  fi
done

echo "Completed $METHOD seeds: $SEEDS"
