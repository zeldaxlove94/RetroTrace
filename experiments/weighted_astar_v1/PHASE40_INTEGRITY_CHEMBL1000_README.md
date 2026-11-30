# Phase 40: integrity-corrected ChEMBL-1000

Run the unchanged Phase-36/38 Stage-1 Weighted A* policy on all 1,000 frozen
ChEMBL targets, with the online heavy-element atom-source filter. No retuning.
This phase is single-stage generalization; it does not launch fallback.

## Assets and fairness

- Targets: the original Phase-34 `frozen_assets/targets.jsonl` (1,000 unique).
- Stock: the original published `origin_dict.csv`, 23,081,629 rows; raw `mol`
  membership, without a stock-wide RDKit rewrite.
- Preserve all targets, and report all/999 training-non-overlap/1 overlap.
- Weight 1.5, complexity h, Dual-5+5, generator-score, branch-balanced,
  100 logical requests, 300 seconds, seed 42, necessary heavy-element filter.
- Twelve deterministic modulo shards (84/83 targets each), GPU 0 by default,
  three simultaneous processes, four batches. Do not change concurrency based
  on observed formal outcomes.
- New shard `s` reads raw candidates only from old Phase-34 shard `s % 4`.
  Ranked old actions and old success decisions are never reused. Filter,
  renormalize and rebuild actions; generate missing raw candidates normally.
- All formal filtered caches and result files are isolated from Phase 34 and
  from the one-target engineering smoke. Logical hits still count as requests.
- Cached concurrent elapsed time is descriptive, not cold-start speed evidence.

## Install and run (in tmux, after Phase 39 has ended)

```bash
cd ~/deepseek/DGTA_NG
sha256sum weighted_astar_v1_phase40_integrity_chembl1000_v1.zip
unzip -o weighted_astar_v1_phase40_integrity_chembl1000_v1.zip -d .
GPU=0 bash experiments/weighted_astar_v1/run_phase40_integrity_chembl_all.sh
```

The all-in-one command prints RAM/disk status, runs CPU protocol regressions,
freezes assets and source identity, runs the original frozen smoke target,
launches four three-process batches, and strictly combines all 1,000 results.
The smoke may succeed or fail; it is an engineering check and cannot select
the formal target set or parameters. The historical 100-target pilot is not
repeated; all 1,000 targets must run irrespective of the smoke outcome.

Rerun the same command after an interruption. Freeze bytes are immutable and
completed per-target files resume only when the configuration fingerprint
matches. Do not delete an old freeze or overwrite core code to bypass a hash
error. Post the error if a source or software check fails.

The deployment zip contains only the new Phase-40 files. Existing model,
generation, stock and search-core files are checked against their frozen hashes.

## Outputs

```text
work/weighted_astar_chembl1000_v1/phase40_integrity_v1/
  freeze_manifest.json
  smoke/raw_runner/summary.json
  stage1/shard_0_of_12/raw_runner/targets/*.json
  stage1/shard_0_of_12/raw_runner/summary.json
  ...
  stage1/shard_11_of_12/raw_runner/summary.json
  cache/shard_0_of_12/...
  summary.json
  per_target.jsonl
```

The combiner checks all 12 shards, target order and uniqueness, code/asset
hashes, configuration fingerprints, raw-only cache provenance, request budgets,
integrity counters, and agreement between each summary and its original
target record. All/non-overlap/overlap summaries are generated together.

## Progress / manual combine

```bash
PHASE=work/weighted_astar_chembl1000_v1/phase40_integrity_v1
pgrep -af '[r]un_phase40_integrity_chembl_wrapper.py'
find "$PHASE/stage1" -path '*/raw_runner/targets/*.json' -type f | wc -l
```

After every shard is complete (normally automatic):

```bash
bash experiments/weighted_astar_v1/combine_phase40_integrity_chembl.sh
```

Freeze the final result before rebuilding route-quality and case-study outputs.
External published scores require protocol-qualified context; stock sizes and
underlying reaction models differ across benchmarks and systems.
