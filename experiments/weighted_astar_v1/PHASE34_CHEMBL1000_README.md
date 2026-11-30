# Phase 34 — frozen ChEMBL-1000 second-benchmark audit

## Purpose

Phase 34 tests whether the already frozen DGTA policy and search system transfer
from PaRoutes n5 to a challenge-filtered medicinal-chemistry target set. It is
not a new tuning phase. PaRoutes outcomes, ChEMBL outcomes, or published
baselines may not be used to alter the model, branch probabilities, candidate
budget, heuristic, search weight, or fallback order.

The primary second benchmark is ChEMBL-1000 from PDVN (ICML 2023), subsequently
used by GuideRetro (IJCAI 2026). The original construction retained ChEMBL
molecules whose molecular weight, Bertz coefficient, logP, and TPSA were each
at least the corresponding mean of the Retro*-190 set, removed known starting
materials, and randomly selected 1,000 targets. This is a deliberately difficult
drug-like benchmark, not a random sample of all ChEMBL.

## Frozen assets

| Asset | Required identity |
|---|---|
| `chembl_1000.pkl` | 73,658 bytes; SHA256 `46914fd9b5017d035a839acd09a38928133449c4fcc5106f06ec586363302a81` |
| `origin_dict.csv` | 1,292,471,932 bytes; 23,081,629 data rows; SHA256 `92b490c76e741212c82e177b22a89687aab0e53c4c78772aed333e540d0e38d8` |

The target pickle in the GuideRetro repository is byte-identical to the asset
audited for this phase. It contains exactly 1,000 singleton SMILES lists and
only inert list/string pickle opcodes. Never load an unaudited external pickle
directly.

`origin_dict.csv` is the stock used by the Retro* evaluation path in the
author-provided `retro_data.zip`. It is not the same asset as FusionRetro's
`zinc_stock_17_04_20.hdf5`, whose HDF index contains 17,422,831 rows. Do not
substitute the HDF file while claiming the published ChEMBL-1000 protocol.

The repositories supplying these benchmark artifacts do not declare a
repository-level license. ChEMBL itself is CC BY-SA 3.0, but that does not
automatically license all redistributed code, model, or eMolecules artifacts.
For that reason, this package records hashes and source links but does not
redistribute either benchmark asset.

## Download on the server

```bash
cd ~/deepseek/DGTA_NG
mkdir -p work/weighted_astar_chembl1000_v1/downloads

wget -O work/weighted_astar_chembl1000_v1/downloads/chembl_1000.pkl \
  https://raw.githubusercontent.com/L-AJ/GuideRetro/main/Data/Test/chembl_1000.pkl

wget -O work/weighted_astar_chembl1000_v1/downloads/retro_data.zip \
  "https://www.dropbox.com/scl/fi/cchn0wjz8j0dqxhr0qrom/retro_data.zip?rlkey=kqz60ec7vx7087vg1o63nucyo&e=1&dl=1"

unzip -j -o \
  work/weighted_astar_chembl1000_v1/downloads/retro_data.zip \
  dataset/origin_dict.csv \
  -d work/weighted_astar_chembl1000_v1/assets
```

The ZIP is about 1.33 GB and `origin_dict.csv` expands to about 1.29 GB.

## Mandatory CPU audit

```bash
python -u experiments/weighted_astar_v1/audit_phase34_chembl_assets.py \
  --targets-pkl work/weighted_astar_chembl1000_v1/downloads/chembl_1000.pkl \
  --stock-csv work/weighted_astar_chembl1000_v1/assets/origin_dict.csv \
  --training-products work/ord_retro_50k_closed_v2_model_inputs/train.model.jsonl \
  --output-dir work/weighted_astar_chembl1000_v1/frozen_assets \
  | tee work/weighted_astar_chembl1000_v1/assets_audit.log
```

Expected target/stock checks are:

- 1,000 valid and canonically unique targets;
- all 1,000 raw strings already equal RDKit canonical isomeric SMILES;
- 23,081,629 nonblank stock records;
- zero exact target-stock overlap;
- target and stock hashes exactly matching the table above.

The script outputs `NO_GO` until the canonical overlap against the frozen ORD
training products has completed. Zero overlap produces `GO`; nonzero overlap
produces `GO_WITH_STRATIFICATION`. In the latter case, preserve every target and
report the complete result plus predeclared overlap/non-overlap strata; do not
remove targets after seeing search outcomes.

## Predeclared execution order

1. One-target smoke: engineering only.
2. Deterministic locked 100-target pilot: runtime and failure-mode audit only.
3. Full 1,000-target Stage-1 evaluation regardless of whether the pilot score
   is flattering, provided the engineering chain is valid.
4. Optional failure-only frozen fallback as a separate extra-budget result.
5. GDB17-1000 only as an optional synthetic-space stress test after the
   ChEMBL result is frozen.

## Phase-34B execution

After the asset audit reports `GO` or `GO_WITH_STRATIFICATION`, install the
Phase-34B package and rerun the 50-second audit once so its corrected gate and
complete overlap-SMILES list are frozen. Then:

```bash
python experiments/weighted_astar_v1/smoke_test_phase34_stock_loader.py
bash experiments/weighted_astar_v1/run_freeze_phase34_chembl1000.sh
GPU=0 bash experiments/weighted_astar_v1/run_phase34_smoke.sh
```

Run the locked pilot in two terminals:

```bash
GPU=0 SHARD=0 bash experiments/weighted_astar_v1/run_phase34_pilot100_shard.sh
```

```bash
GPU=1 SHARD=1 bash experiments/weighted_astar_v1/run_phase34_pilot100_shard.sh
```

Combine the pilot without changing any parameter:

```bash
bash experiments/weighted_astar_v1/combine_phase34_pilot100.sh
```

Then run the mandatory full 1,000 targets. The default is one process per GPU
and two sequential shards per process to limit host-memory duplication from the
23.08-million-entry stock. If host RAM is confirmed ample, set
`WORKERS_PER_GPU=2` to launch both shards concurrently on each A800.

```bash
GPU=0 WORKERS_PER_GPU=1 bash experiments/weighted_astar_v1/run_phase34_full_stage1_gpu.sh
```

```bash
GPU=1 WORKERS_PER_GPU=1 bash experiments/weighted_astar_v1/run_phase34_full_stage1_gpu.sh
```

After all four shards finish:

```bash
bash experiments/weighted_astar_v1/combine_phase34_full1000.sh
```

The primary result is
`work/weighted_astar_chembl1000_v1/full1000_summary.json`.

Stage 1 must reuse the final PaRoutes configuration without modification:
DGTA Dual-5+5, generator-score ranking, branch-balanced probabilities,
AND-state Weighted A* with `w=1.5`, the fixed complexity heuristic, 100 logical
requests, 300 seconds, and seed 42. The primary paper result is the single-stage
100-request success rate. Any fallback result is reported separately because it
uses additional budget.

## Required reporting

- stock-connected success count/rate and Wilson 95% CI;
- logical requests, successes per 1,000 requests, and request-budget curve;
- termination distribution and descriptive elapsed time;
- successful-route reaction count;
- exact target, stock, training, model, code, and output hashes;
- overall and training-overlap-stratified results if overlap is nonzero;
- published systems only as protocol-qualified end-to-end context.

## Primary sources

- [PDVN paper (ICML 2023)](https://proceedings.mlr.press/v202/liu23w.html)
- [PDVN code and asset link](https://github.com/DiXue98/PDVN)
- [GuideRetro paper (IJCAI 2026)](https://www.ijcai.org/proceedings/2026/0611.pdf)
- [GuideRetro code and ChEMBL target file](https://github.com/L-AJ/GuideRetro)
- [Retro* paper (ICML 2020)](https://proceedings.mlr.press/v119/chen20k.html)
- [ChEMBL official portal and license notice](https://www.ebi.ac.uk/chembl/)
- [GDB official download terms](https://gdb.unibe.ch/downloads/)

