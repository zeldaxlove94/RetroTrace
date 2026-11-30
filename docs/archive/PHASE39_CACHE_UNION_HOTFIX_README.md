# Phase 39 cache-union hotfix v1

## Trigger

The initial freeze found the same legacy cache key in multiple historical
Phase-33 shard caches with byte-different JSON content. The strict v1 union
builder stopped before any Phase-39 target search began.

## Policy

The hotfix compares only the legacy raw payload that can influence rebuilt
filtered actions: product/mapping identity, model and generation metadata,
DGTA features, raw branch candidates, and label policy.

- byte-identical duplicates are deduplicated;
- byte-different entries with identical raw semantic payloads are deduplicated
  because old ranked actions and operational metadata are never reused;
- entries whose raw semantic payloads differ are omitted from the union and
  regenerated during Phase 39.

This changes cache reuse only. Targets, models, generation, filtering, ranking,
search budgets, seeds, and success definitions remain frozen.

## Apply

```bash
cd ~/deepseek/DGTA_NG
sha256sum weighted_astar_v1_phase39_cache_union_hotfix_v1.zip
unzip -o weighted_astar_v1_phase39_cache_union_hotfix_v1.zip -d .

python -m py_compile \
  experiments/weighted_astar_v1/prepare_phase39_legacy_cache_union.py \
  experiments/weighted_astar_v1/smoke_test_phase39_integrity_full_n5_fallback.py

python experiments/weighted_astar_v1/smoke_test_phase39_integrity_full_n5_fallback.py
bash experiments/weighted_astar_v1/run_freeze_phase39_integrity_full_n5_fallback.sh
```

The smoke test must report nine checks including
`ambiguous_raw_cache_regeneration`. The rerun is idempotent and removes only
ambiguous links inside the Phase-39 union; all historical source cache files
remain untouched.
