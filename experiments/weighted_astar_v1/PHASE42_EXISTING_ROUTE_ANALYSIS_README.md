# Phase 42: existing-route analysis (CPU only)

This is post-hoc explanation of the frozen integrated pipeline. No training,
model generation, GPU search, tuning, or replacement of a benchmark result is
performed. Run after Phases 38--41 have completed. The old unfiltered Phase-35
selector must not be used for current paper evidence.

## Run on the server

Upload `weighted_astar_v1_phase42_existing_route_analysis_v1.zip` to the project
root, then run in the existing `deepseek-ft` environment:

```bash
cd ~/deepseek/DGTA_NG
unzip -o weighted_astar_v1_phase42_existing_route_analysis_v1.zip
bash experiments/weighted_astar_v1/run_phase42_existing_route_analysis.sh
```

No `GPU=...` argument is needed. RDKit and the Python standard library are the
only runtime dependencies. No new packages or models need downloading. Stock
paths can be set through `PAROUTES_STOCK` and `CHEMBL_STOCK`; contents must still
match the frozen hashes. The 23-million-row ChEMBL CSV is streamed once after
hash verification; only queried molecules are retained. This avoids holding
the full stock in RAM. Runtime is CPU/disk dependent, usually minutes to tens
of minutes, not another multi-day search; it has not been measured on server
175. Progress is printed during route reads, inventory scanning and audits.

## Inputs and provenance

The source script locks SHA256 identities for Phase 41 paired comparison and
500 rows, Phase 38 full Stage 1, Phase 39 final cascade, Phase 40 full ChEMBL,
and both benchmark stocks. It reads all 1,500 saved branch-ablation records,
10,000 full-n5 Stage-1 records, 1,000 ChEMBL records, and the 635 successful
fallback records (13,135 records, including failed/partial Stage-1 routes).

The Phase-41 manifest supplies the frozen Dual raw paths and hashes. Fallback
shard membership comes from the Phase-39 locked summaries, not target-number
modulo. Raw status, requests, elapsed values and successful action counts are
cross-checked with the frozen per-target records. Every raw input retains its
own path and SHA256 in the output. Malformed/missing source data abort; no
partial analysis is labelled complete.

The raw route audit checks nonempty parseable molecules, the necessary
non-hydrogen element-source inequality, connected acyclic occurrence-aware
frontier replay, agreement with saved stock annotations and saved unresolved
frontiers, and stock membership against the correct benchmark inventory.
PaRoutes text stock is canonicalized as in its runner; ChEMBL published CSV
`mol` strings are matched directly without whole-stock standardization.

For unordered Retro*-0 exports, the existing independently tested occurrence
parser is reused. Strict identity self-loops are listed and excluded from
route-shape metrics, rather than silently counted as chemical reactions.
Saved search actions and reconstructed reaction occurrences are separate
metrics because AND-state set operations can expand several occurrences.

## Outputs

Directory: `work/weighted_astar_route_analysis_v1/phase42_existing_routes_v1/`

- `analysis_plan.json`: source hashes, interpretation boundaries and software
  receipts saved before raw route inspection.
- `summary.json`: all cohort counts, branch-source participation, complete
  262/34/48/156 paired groups, route audit issues, common-success route shape,
  exploratory paired bootstrap intervals and cascade accounting.
- `route_analysis.jsonl`: all 13,135 records, including failures and cases
  needing review; metrics, source profiles and raw receipts.
- `case_selection.json`: eligibility counts, deterministic choices and first
  five candidates per stratum.
- `case_routes.json`: audited selected routes, source annotations and molecule
  trees; counterpart status for the paired examples.
- `analysis_report.md`: readable cohort and selection report.

Return `summary.json`, `case_selection.json`, `case_routes.json`, and
`analysis_report.md` for interpretation and figure preparation. This package
selects and audits cases; publication figure rendering follows after the
received routes are checked. Existing result files are never modified. A
nonempty analysis output is never overwritten; use a new `PHASE42_OUTPUT`
directory for an explicitly labelled revised analysis.

## Selection rules, declared before drawing

All selections are exploratory because aggregate benchmark and ablation
outcomes are already known. They cannot establish independent causal DGTA
benefit. Do not replace a selected case for visual appeal or a preferred story.

- A: full-n5 Stage-1 success, 3--5 actions, success-request IQR, mixed sources.
- B: ChEMBL non-training-overlap success, 3--5 actions, success-request IQR;
  prefer mixed sources, explicitly record relaxation only if none exist.
- C: final cascade failure with a nonempty saved Stage-1 partial route and
  unresolved frontier. Primary stratum is Stage-1 time limit, falling back to
  expansion limit only if empty. This is labelled a Stage-1 snapshot of a
  final failure, not a reconstruction of the final fallback trajectory.
- D: one of the 34 Dual-only successes with a verified Edit-only route step.
- E: one of the 48 Product-only successes; a counterexample to universal
  benefit from the fixed branch allocation.
- F/G: targets newly recovered at fallback Stage 2/3, with extra-budget label.

A/B/C retain the corrected case-plan rules. D/E/F/G are new declared strata.
Rank by ascending `SHA256("dgta-bio-case-study-v1|<panel>|<target_id>")`, save
the first five, and choose the first. No eligible case means an explicit empty
panel, with no quiet change to the rules. All seven strata are candidate
panels; a paper can use fewer in the main figure and retain the rest in SI.

## Evidence boundaries

Keep Product-10 310/500 (62.0%), Dual 296/500 (59.2%), Edit-10 172/500 (34.4%)
and the nonsignificant Dual--Product contrast. Non-significance is not
equivalence. Branch source labels describe generation provenance, not a causal
estimate or proof of necessity. A shared-source step is not Edit-exclusive.
Absence from the saved Product route does not prove absence from its candidate
pool. Route-shape comparisons use common-success targets only (262 for
Dual/Product, 161 for Dual/Edit), and report audit denominators explicitly.
Bootstrap intervals are exploratory, not a new confirmatory testing family.

Final PaRoutes coverage 74.86% includes extra stage budgets; ChEMBL 69.0% is
Stage 1 only. Cached concurrent wall times cannot prove exclusive GPU speedup.
Passing the element check and inventory audit does not establish chemical or
experimental validity. Any audit discrepancy is retained, reported as
`NEEDS_REVIEW`, and exits with code 2 after writing the analysis. Frozen
success counts are never silently revised or concealed by this script.
