# Phase 32 invalid-candidate hotfix

## Trigger

PaRoutes n5 Stage-1 shard 1 stopped after 653 completed targets when RDKit
could not reparse the generated precursor candidate:

```text
CCOC(=O)C1=Cc2oc(cc2Br)=CC(F)=C1
```

The exception originated in `mol_features` and aborted the whole shard.

## Fix

`SingleStepExpander._rerank` now rejects an individual precursor candidate
when its combined canonical SMILES cannot be parsed for molecular features.
Remaining candidates are scored and normalized normally. If every candidate is
invalid, the expansion returns no actions and the search treats it as a dead
end.

This is an exception-handling fix, not a search-policy or hyperparameter
change. Completed targets are retained. Re-running the shard without
`--overwrite` resumes from the first missing per-target result.

## Validation

```bash
python -m py_compile \
  experiments/weighted_astar_v1/single_step_expander.py \
  experiments/weighted_astar_v1/smoke_test_invalid_candidate_filter.py

python experiments/weighted_astar_v1/smoke_test_invalid_candidate_filter.py
```

Expected smoke result:

```text
{'status': 'PASS', 'checks': ['invalid_candidate_rejected', 'valid_candidate_retained', 'probability_renormalized']}
```

Patched file SHA-256 values:

```text
32786e7fd311126ed2cbca583b4d1e550370afa4f7736fddd1ffc6f8e121431e  experiments/weighted_astar_v1/single_step_expander.py
c67adbf4bfb09ea2c04083e18363792d783f6393b83995302d6b5a3ecc24b452  experiments/weighted_astar_v1/smoke_test_invalid_candidate_filter.py
```
