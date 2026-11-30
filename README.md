# RetroTrace

Source-preserving evaluation of search allocation and generation policies in
LLM-based multistep retrosynthesis.

Repository: https://github.com/zeldaxlove94/RetroTrace

Working code release for **Evaluating Search Allocation and Generation Policies
in LLM-Based Multistep Retrosynthesis**. This repository preserves the project's
planning sources, provides chemistry-only regressions, and documents the frozen
evaluation protocol. Publication metadata and the public license are pending.

## What is evaluated

The workflow combines reaction-center/edit-conditioned and product-only
precursor generation with source-preserving fusion, a necessary per-element
atom-source gate, and inventory-aware AND-state search. Candidate provenance,
search performance and chemical support are distinct quantities.

On the fixed 500-target cohort, the recorded Weighted A* configuration reached
59.2% computational coverage, versus 55.4% for MEEA*-style, 49.0% for Retro*-0
and 41.2% for MolSetMCTS under the shared candidate policy. Product-only-10
reached 62.0%, Dual-5+5 59.2%, and Edit-only-10 34.4%; the paired comparison did
not establish a Dual advantage over Product-only. Full-n5 Stage 1 reached
68.51%; additional-budget fallback reached 74.86%. Frozen ChEMBL coverage was
69.0%. See [the frozen protocol](configs/paper_protocol.json) and
[aggregate results](results/frozen_aggregate_results.json).

## Install and run CPU checks

Python 3.10 or newer is required. The tested chemistry-only requirements are
separate from the unpinned GPU dependency inventory.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv/Scripts/Activate.ps1
python -m pip install -r requirements-cpu.txt
python scripts/run_cpu_checks.py
```

The checks run actual production AND-state, budget/cycle, element-source and
route-reconstruction logic on synthetic fixtures. They load no neural weights,
perform no GPU search and download no benchmark data. Passing them does not
reproduce the paper's model-dependent results.

## Model-dependent planning

1. Obtain model weights, adapters and inventories under their respective terms.
   They are **not bundled** here; see [assets and access](docs/ASSETS.md).
2. Prepare a compatible CUDA environment using
   [requirements-inference.in](requirements-inference.in) as a dependency
   inventory, not an exact archived lock.
3. Freeze your local asset paths with the original
   `experiments/weighted_astar_v1/freeze_manifest.py`.
4. Check the portable launch command before executing it:

```bash
python scripts/run_search.py --targets targets.jsonl --stock stock.txt \
  --manifest model_manifest.json --output-dir outputs/example --dry-run
```

Omit `--dry-run` only when assets are present and you intend to run inference.
The helper retains the original 100-request/300-second, seed-42 policy and
labels arbitrary input as an engineering run. It does not claim a new official
benchmark measurement. [Reproduction details](docs/REPRODUCING.md) distinguish
fresh runs from the archived cached evaluations.

## Layout

- `experiments/weighted_astar_v1/`: unchanged planning, adapters, integrity
  filters, evaluation/analysis and historical phase launchers.
- `experiments/reranker_v1/` and top-level training helpers: dependencies of
  the original graph, adapters and optional fallback scorer.
- `scripts/`: portable launch, asset download and verification helpers.
- `configs/`: frozen protocol, model-path template and fixed cohort IDs.
- `results/`: numerical aggregates; no proprietary inventory or full model cache.
- `source_manifest.json`: hashes of copied original sources and companion docs.

Phase names are retained for provenance. Historical launchers contain original
server paths and sometimes pre-correction protocols; use the corrected
Phase36–42 documentation and the portable helper intentionally. Do not treat
all historical outputs as current evidence.

## Release status

The author has selected **RetroTrace** as the software name and authorized
public code release under `zeldaxlove94/RetroTrace`. Upload and public-access
verification are being completed; no open-source license grant is made yet.
See [license status](LICENSE_PENDING.md), [citation status](CITATION_PENDING.md)
and [release checklist](docs/RELEASE_CHECKLIST.md). A stable public code/data
archive and author-approved model access terms are still needed for submission.
