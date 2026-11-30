# Confirmatory-500 route-quality audit (Phase 28)

This phase reads existing frozen Phase-19/20/24/27 route files. It does not
call DGTA, run a search, or use a GPU.

## Metric boundary

PaRoutes reference reaction nodes contain reaction-template SMARTS. DGTA route
files contain complete product and precursor molecules without those template
identifiers. Therefore this phase does **not** report official reaction-template
Top-1/5/10. It reports:

- stock-connected success and first-route reaction count;
- longest linear route (LRR) and number of leaves;
- Dice overlap of stock leaves, all molecule nodes, and molecule-defined
  reaction steps;
- exact rooted molecule-tree recovery after canonicalization.

Ordered AND-state actions are replayed against the current unresolved frontier.
This preserves cases where a molecule is solved, reintroduced by a different
branch, and later solved by another action. `search_action_count` records the
stored action sequence length; `reaction_count` records reaction occurrences
in the unfolded route tree.

Syntheseus MCTS/Retro*-0 serializes selected reaction edges without promising
root-to-leaf order. Those routes are reconstructed with a constrained
topological matcher. Retro*-0 assigns an edge to one molecule occurrence;
MolSetMCTS preserves its set-state semantics and expands all currently
represented occurrences of the selected canonical molecule.

Some Syntheseus exports contain a canonical identity self-loop of the form
`product -> [product]`. It cannot belong to a finite synthesis tree and does
not represent a chemical transformation. The audit excludes it from tree
reconstruction and `reaction_count`, retains it in `search_action_count`, and
reports it explicitly as `ignored_identity_action_count`.

The exact `paroutes-n5-01156` failure is included under `testdata/` as a
regression fixture. The smoke test verifies that its 16 stored edges contain
one audited identity self-loop and that the remaining 15 edges reconstruct to
the 10 declared stock terminals.

The latter three are clearly labelled supplementary molecule-tree metrics.

## Reference asset

Download the official 10,000 n5 reference routes once:

```bash
cd /home/lyq/deepseek/PaRoutes-main/data
wget -O ref_routes_n5.json \
  "https://zenodo.org/records/7341155/files/ref_routes_n5.json"
md5sum ref_routes_n5.json
```

Expected MD5:

```text
1da36cbada13175668c66546db6fd952  ref_routes_n5.json
```

## Run

```bash
cd ~/deepseek/DGTA_NG
python -m py_compile \
  experiments/weighted_astar_v1/analyze_confirm500_route_quality.py \
  experiments/weighted_astar_v1/smoke_test_confirm500_route_quality.py
python experiments/weighted_astar_v1/smoke_test_confirm500_route_quality.py
bash -n experiments/weighted_astar_v1/run_confirm500_route_quality.sh
bash experiments/weighted_astar_v1/run_confirm500_route_quality.sh
```

Expected runtime is CPU-only and mainly determined by loading the 82 MB
reference JSON. No model weights are loaded.

Return:

```text
work/weighted_astar_paroutes_n5/simplified_confirm500_v1/route_quality_v1/summary.json
work/weighted_astar_paroutes_n5/simplified_confirm500_v1/route_quality_v1/per_target_route_quality.jsonl
```
