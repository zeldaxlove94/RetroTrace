# Public search baseline: Syntheseus MCTS smoke (Phase 21)

This smoke test answers one question only: can the frozen DGTA dual-branch
single-step model run through Syntheseus v0.8.0's public `MolSetMCTS` API with
the same PaRoutes n5 stock and a measurable reaction-model request budget?

The MCTS settings are copied from the public Syntheseus PaRoutes tutorial:

- binary stock-connected solution reward;
- constant value 0.5;
- reaction-model probability policy with temperature 3;
- PUCB with bound constant 100.

The DGTA candidate policy is the frozen simplified policy from Phase 20:
dual 5+5 generation, generator score, and branch-balanced probabilities.
This is a development smoke only; it does not establish comparative
performance and does not inspect reserved PaRoutes targets.

`fix1` also updates the DGTA-to-Syntheseus adapter so generator-score actions
may correctly carry `reranker_score: null`; the effective generator policy
score is preserved in reaction metadata and covered by a CPU contract test.

## Run

```bash
unzip -o weighted_astar_v1_mcts_smoke_phase21_fix1.zip -d .
GPU=0 bash experiments/weighted_astar_v1/run_mcts_smoke.sh
```

The wrapper first runs a CPU toy compatibility check, then runs one frozen
development target with at most 10 nominal Syntheseus model requests and 120
seconds. `MolSetMCTS` can expand several molecules in its final iteration, so
the JSON explicitly reports any request-limit overshoot.

## Return one file

```text
work/weighted_astar_paroutes_n5/mcts_smoke_v1/raw_runner/summary.json
```

If this passes, freeze a 50-target development pilot at 100 requests and 300
seconds before committing to a 500-target paired baseline.
