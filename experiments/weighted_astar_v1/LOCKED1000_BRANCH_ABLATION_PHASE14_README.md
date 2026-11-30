# Locked-1000 branch ablation (Phase 14)

This post-hoc component ablation selects 100 targets from each completed locked
500-target cohort using an outcome-independent SHA-256 rank. Search parameters and
the 100-request budget remain frozen.

It compares:

- `product`: Product generator only;
- `edit`: DGTA reaction-center-conditioned Edit generator only;
- `dual`: the existing frozen Product + Edit result on the same 200 targets.

Product-only still uses DGTA confidence features in the frozen reranker. Therefore
this experiment isolates the structured Edit branch and branch complementarity; it
does not remove every DGTA-derived feature.

## 1. Install and freeze the 200-target subset

```bash
bash -n experiments/weighted_astar_v1/run_freeze_locked1000_branch_ablation.sh
bash -n experiments/weighted_astar_v1/run_locked1000_branch_ablation.sh
bash -n experiments/weighted_astar_v1/combine_locked1000_branch_ablation.sh
python -m py_compile experiments/weighted_astar_v1/locked1000_branch_ablation_protocol.py
bash experiments/weighted_astar_v1/run_freeze_locked1000_branch_ablation.sh
```

## 2. Run both branches in parallel

Terminal/GPU 0:

```bash
GPU=0 MODE=product bash experiments/weighted_astar_v1/run_locked1000_branch_ablation.sh
```

Terminal/GPU 1:

```bash
GPU=1 MODE=edit bash experiments/weighted_astar_v1/run_locked1000_branch_ablation.sh
```

Each command is resumable with the same configuration and output directory.

## 3. Compare with the existing Dual result

```bash
bash experiments/weighted_astar_v1/combine_locked1000_branch_ablation.sh
```

Authoritative result:

```text
work/weighted_astar_paroutes_n5/locked1000_branch_ablation_v1/comparison.json
```
