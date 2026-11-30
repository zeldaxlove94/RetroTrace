# MEEA*-style shared-heuristic smoke (Phase 25)

This development-only smoke answers whether the frozen DGTA one-step policy
can run through a controlled adaptation of the public MEEA* node-selection
rule before any larger comparison is started.

The controlled factors are the same as simplified Weighted A*: DGTA Dual-5+5,
generator-score ranking, branch-balanced probabilities, the PaRoutes n5 stock,
the AND-state representation, the complexity heuristic, and the logical
expansion-request budget. The changed factor is node selection: 100 P-UCB
look-ahead simulations (`c_puct=4.0`) collect existing-tree openings and the
minimum `g+h` opening is expanded.

This package does **not** contain the MEEA*-PC path-consistency value model and
must be reported as `MEEA*-style shared-heuristic`, not as a reproduction of
MEEA*-PC. The implementation was checked against official MEEA commit
`6fa6ef415ba27746a7e9b244f263465c8c2fcb88`.

## Run

```bash
cd ~/deepseek/DGTA_NG
unzip -o weighted_astar_v1_meea_shared_smoke_phase25.zip -d .
GPU=0 bash experiments/weighted_astar_v1/run_meea_shared_heuristic_smoke.sh
```

The wrapper first runs CPU regressions, then runs the already frozen
development target `paroutes-n5-04927` with at most 10 logical requests and
120 seconds. Success is not required for an engineering smoke; compilation,
schema, request accounting, route export, and clean termination are checked.

## Return one file

```text
work/weighted_astar_paroutes_n5/meea_shared_smoke_v1/summary.json
```

If the smoke is structurally correct, the next experiment is a 50-target
development audit. No Confirmatory-500 target is run or inspected yet.
