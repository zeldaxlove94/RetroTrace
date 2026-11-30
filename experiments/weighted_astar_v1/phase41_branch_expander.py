#!/usr/bin/env python3
"""Single-branch Beam-10 expansions; Product control bypasses DGTA inference."""

from collections import Counter

from integrity_expander import IntegrityConstrainedSingleStepExpander
from single_step_expander import ExpansionCache, canonical_molecule, stable_hash
from phase41_branch_ablation_protocol import generation


class Phase41BranchExpander(IntegrityConstrainedSingleStepExpander):
    def __init__(self, *args, **kwargs):
        self.component_counters = Counter()
        super().__init__(*args, **kwargs)
        self.generation_config = generation(self.branch_mode)
        self.namespace = stable_hash({"manifest_fingerprint": self.manifest["fingerprint"],
                                      "generation": self.generation_config})
        self.cache = ExpansionCache(self.cache.root.parent, self.namespace)

    def _dgta_prediction(self, canonical, mapped):
        if self.branch_mode == "product":
            return {"predicted_actions": [], "predicted_center_atom_maps": [],
                    "confidence_features": {}, "predicted_edit_count": 0,
                    "bypassed_for_product_control": True}
        self.component_counters["dgta_forward_calls"] += 1
        return super()._dgta_prediction(canonical, mapped)

    def candidate_metrics(self):
        names = ("expansion_appearances", "generated_sequences_considered",
                 "valid_sequences_considered", "unique_valid_precursors_considered",
                 "accepted_unique_actions_considered", "dgta_forward_calls")
        return {key: self.component_counters[key] for key in names}

    def expand(self, product_smiles, force=False):
        canonical = canonical_molecule(product_smiles)
        if not canonical:
            raise ValueError("Invalid product")
        cached = None if force else self.cache.get(canonical)
        if cached is not None:
            self.filtered_cache_hits += 1
            self.cache_hits += 1
            cached["cache_hit"] = True
            result = cached
        else:
            # force=True bypasses every legacy raw cache. Generate ten new
            # beams, filter them and rebuild generator-score probabilities.
            result = super().expand(canonical, force=True)
        branches = result["branch_candidates"]
        inactive = "edit" if self.branch_mode == "product" else "product"
        if branches.get(inactive):
            raise RuntimeError("Inactive branch leaked into single-branch control")
        candidates = branches.get(self.branch_mode, [])
        if len(candidates) != 10:
            raise RuntimeError(f"Expected ten generated sequences; observed {len(candidates)}")
        self.component_counters["expansion_appearances"] += 1
        self.component_counters["generated_sequences_considered"] += len(candidates)
        valid = [c["canonical"] for c in candidates if c.get("canonical")]
        self.component_counters["valid_sequences_considered"] += len(valid)
        self.component_counters["unique_valid_precursors_considered"] += len(set(valid))
        self.component_counters["accepted_unique_actions_considered"] += len(result["actions"])
        return result
