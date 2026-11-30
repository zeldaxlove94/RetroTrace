# Phase 36: necessary chemical-integrity correction

Phase 36 adds a parameter-free candidate constraint before any generated
precursor set enters search.  Every non-hydrogen element present in the
product must be supplied by the listed precursors.  This is a necessary
atom-source condition, not proof that a reaction is feasible.

The historical expander and outputs remain unchanged.  The corrected expander
uses a new cache namespace.  It may read `branch_candidates` from the legacy
cache, but it never reuses legacy ranked `actions`; surviving candidates are
renormalized and ranked again.

## Install and validate

```bash
cd ~/deepseek/DGTA_NG

python -m py_compile \
  experiments/weighted_astar_v1/integrity_expander.py \
  experiments/weighted_astar_v1/smoke_test_integrity_expander.py \
  experiments/weighted_astar_v1/run_integrity_weighted_astar_pilot.py \
  experiments/weighted_astar_v1/combine_phase36_integrity_confirm500.py

python experiments/weighted_astar_v1/smoke_test_integrity_expander.py

bash -n experiments/weighted_astar_v1/run_phase36_integrity_smoke.sh
bash -n experiments/weighted_astar_v1/run_phase36_integrity_confirm500_shard.sh
bash -n experiments/weighted_astar_v1/run_phase36_integrity_confirm500_gpu.sh
bash -n experiments/weighted_astar_v1/combine_phase36_integrity_confirm500.sh
```

## GPU smoke

```bash
GPU=0 bash experiments/weighted_astar_v1/run_phase36_integrity_smoke.sh
```

The summary must report:

- `run_config.integrity_mode = heavy_element_conservation_v1`;
- a new `cache_namespace` different from `legacy_raw_cache.namespace`;
- `route_success_definition` containing the necessary heavy-element condition;
- per-target `result.integrity_filter_metrics`.

## Fixed Confirmatory-500 reevaluation

Only start this after inspecting the smoke output.

Before launching three processes per GPU, inspect current resources:

```bash
nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu \
  --format=csv,noheader,nounits
free -h
pgrep -af run_integrity_weighted_astar_pilot.py || true
```

Three processes are intended for an otherwise available 80-GB GPU when each
process remains below 20 GB. If another user or an earlier Phase-36 process is
present, reduce the process count rather than oversubscribing it.

The accelerated default is six shards, with three processes per 80-GB GPU:

```bash
GPU=0 NUM_SHARDS=6 SHARDS="0 2 4" bash \
  experiments/weighted_astar_v1/run_phase36_integrity_confirm500_gpu.sh
```

```bash
GPU=1 NUM_SHARDS=6 SHARDS="1 3 5" bash \
  experiments/weighted_astar_v1/run_phase36_integrity_confirm500_gpu.sh
```

Operational resume is supported.  `STOP_AFTER=5` may be used for an initial
bounded check; rerun the same command without `STOP_AFTER` to continue.

After both shard summaries report 250 records:

```bash
NUM_SHARDS=6 bash experiments/weighted_astar_v1/combine_phase36_integrity_confirm500.sh
```

Do not compare these outputs with legacy claims as if both measured chemical
route validity.  Legacy rates are graph-connectivity audit history; Phase 36
rates require every selected action to pass the stated necessary condition.

## Procedural reference

The integrity-review and RDKit implementation checks used the procedural
guidance in: Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M.
(2026). *Scientific Agent Skills: A Library of Procedural Knowledge for
Research Agents*. arXiv:2609.00065. https://doi.org/10.48550/arXiv.2609.00065
