# Reproducing the recorded protocol

## Three levels of verification

1. `scripts/verify_source_manifest.py` checks unchanged source identities.
2. `scripts/run_cpu_checks.py` checks search/route invariants on synthetic data.
3. The model-dependent evaluations require the exact trained assets, targets,
   inventories, model configuration and declared cache policy.

Levels 1 and 2 are available from this code package. No full GPU rerun was
performed while preparing it. Frozen model files, processed training splits,
training/environment records and compact saved results are now public at
the revisions in [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md). Legacy raw
generation caches and upstream base weights/inventories are not bundled.

## Fresh engineering run

Prepare `targets.jsonl` with `target_id`, `product_smiles` and optional
zero-based `source_index`. Give a text inventory to `--stock`. First inspect:

```bash
python scripts/run_search.py --targets targets.jsonl --stock stock.txt \
  --manifest model_manifest.json --output-dir outputs/example --dry-run
```

The launch helper accepts local paths and invokes the unchanged corrected
Weighted A* runner. Its fixed settings are 100 logical requests, 300 seconds
and seed 42. An empty legacy cache is permitted for fresh generation.
Cold generation under a wall-clock cap can differ from the recorded cached
evaluations; it is not promised to reproduce their exact outcomes or timing.

Use the model builder to create the manifest, supplying actual asset paths:

```bash
python experiments/weighted_astar_v1/freeze_manifest.py \
  --base-model models/base --dgta-checkpoint models/graph.pt \
  --edit-adapter models/edit --product-adapter models/product \
  --reranker-checkpoint models/reranker.pt --repo-root . \
  --output model_manifest.json
```

This command hashes existing files; it does not train or download them.

## Published cohorts and analyses

- Phase36: corrected fixed-500 Weighted A*, Retro*-0, MolSetMCTS and MEEA*-style.
- Phase37: corrected fixed-500 additional-budget fallback.
- Phase38/39: corrected full-n5 Stage 1 and fallback.
- Phase40: frozen ChEMBL-1000 transfer.
- Phase41: retrospective Product/Dual/Edit matched-sequence comparison.
- Phase42: existing-route source/shape analysis and explicit witness normalization.

The original scripts and companion READMEs remain under
`experiments/weighted_astar_v1/`. They contain source/asset hash checks and
historical server paths. Study those checks before adapting paths; do not
rewrite hashes to make an unrelated run appear frozen. `configs/confirm500_target_ids.json`
retains all 500 IDs without selecting by outcome.

The component comparison reuses a frozen Dual run while single-branch controls
have isolated caches. Full-n5 includes development/previously inspected targets.
MEEA*-style omits the original path-consistency-trained value model. Official
reference-route recovery, corrected cold timing and chemical feasibility are
not established by the included aggregates.

## Training entry points

The original graph and adapter training code is retained for inspection:
`train_dgta_retro_v2_typed.py`, `prepare_dgta_retro_v2_sft.py` and
`train_retro_completion_lora.py`. Fallback feature/scorer code is in
`experiments/reranker_v1/`. Exact frozen graph/adapter optimizer, selection,
decoder and environment metadata were verified against the training archive
published with the [frozen models and protocol audits](https://huggingface.co/perrylin315/RetroTrace-models/tree/f3e606d3bd76cb5cb27dea01791e0c09b4fc0d05).
Use those records rather than current CLI defaults for historical settings.
