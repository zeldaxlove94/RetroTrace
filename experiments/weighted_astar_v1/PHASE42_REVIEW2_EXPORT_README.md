# Export two existing Phase-42 review records (CPU only)

The received analysis completed and wrote its outputs with status
`NEEDS_REVIEW`. Two saved Stage-3 unordered reaction exports could not be
assigned completely to an acyclic stock-connected route tree:
`paroutes-n5-04818` and `paroutes-n5-01257`.

This is an unresolved reconstruction finding, not a determination that either
route is invalid. Do not change success counts or relax the parser without
reviewing the existing raw records. No GPU inference or search rerun is needed.

Upload and extract `weighted_astar_v1_phase42_review2_export_v1.zip` in the
project root, then:

```bash
cd ~/deepseek/DGTA_NG
python experiments/weighted_astar_v1/collect_phase42_review2.py
```

Return `phase42_review2_existing_routes.zip`. It contains the original bytes of
the two saved target JSONs, their frozen hashes, and stock membership for every
molecule in those two records. Only the 13,328-line PaRoutes stock is read and
canonicalized; no ChEMBL stock/model/cache is loaded. This should be a short
CPU operation, not a new experiment.

The exporter checks the received analysis SHA256, original stock SHA256 and
both previously recorded raw hashes. It refuses to overwrite its packet and
never writes into benchmark results. The included smoke test checks byte
preservation, stock membership, changed-input rejection and overwrite refusal.

All seven chosen case exports have passed a separate local replay/element
check against their declared inventory annotations. Actual inventory evidence
for these seven cases is still the server audit. Neither a tree audit nor the
element-source inequality establishes reaction feasibility. Chemical case
review is separate from the two unresolved parser records.
