#!/usr/bin/env python3
"""Chemically necessary heavy-element filtering for DGTA expansions.

This module intentionally leaves the frozen legacy expander unchanged.  It
derives a new cache namespace, may read legacy *raw branch generations*, and
always rebuilds actions after applying the integrity filter.
"""

from __future__ import annotations

import collections
import copy
from pathlib import Path
from typing import Any

from rdkit import Chem

from single_step_expander import (
    ExpansionCache,
    SingleStepExpander,
    canonical_molecule,
    stable_hash,
)


INTEGRITY_FILTER = {
    "name": "heavy_element_conservation",
    "version": 1,
    "rule": (
        "For every non-hydrogen element, the summed precursor atom count "
        "must be at least the product atom count."
    ),
    "interpretation": (
        "Necessary atom-source condition only; passing does not establish "
        "reaction feasibility or experimental validity."
    ),
}


def _heavy_element_counts(mol: Chem.Mol) -> collections.Counter[str]:
    return collections.Counter(
        atom.GetSymbol() for atom in mol.GetAtoms() if atom.GetSymbol() != "H"
    )


def audit_precursor_set(product_smiles: str, precursor_smiles: str) -> dict[str, Any]:
    """Audit one canonical product/precursor-set pair.

    Extra atoms in precursors are allowed because leaving groups and
    by-products need not appear in the desired product.  Missing product
    heavy atoms are never allowed.
    """

    product = Chem.MolFromSmiles(str(product_smiles))
    precursor_parts = [value for value in str(precursor_smiles).split(".") if value]
    precursors = [Chem.MolFromSmiles(value) for value in precursor_parts]
    invalid = []
    if product is None or product.GetNumAtoms() == 0:
        invalid.append({"role": "product", "smiles": str(product_smiles)})
    invalid.extend(
        {"role": "precursor", "smiles": smiles}
        for smiles, mol in zip(precursor_parts, precursors)
        if mol is None or mol.GetNumAtoms() == 0
    )
    if not precursor_parts:
        invalid.append({"role": "precursor_set", "smiles": str(precursor_smiles)})
    if invalid:
        return {
            "passes": False,
            "reason": "invalid_smiles",
            "deficits": {},
            "invalid": invalid,
        }

    product_counts = _heavy_element_counts(product)
    precursor_counts: collections.Counter[str] = collections.Counter()
    for precursor in precursors:
        precursor_counts.update(_heavy_element_counts(precursor))
    deficits = {
        element: int(product_counts[element] - precursor_counts[element])
        for element in sorted(product_counts)
        if product_counts[element] > precursor_counts[element]
    }
    return {
        "passes": not deficits,
        "reason": "pass" if not deficits else "missing_product_heavy_atoms",
        "deficits": deficits,
        "invalid": [],
    }


def filter_branch_candidates(
    product_smiles: str, branch: str, candidates: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return candidates satisfying the necessary atom-source condition."""

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for candidate in candidates:
        canonical = str(candidate.get("canonical") or "")
        audit = audit_precursor_set(product_smiles, canonical)
        if audit["passes"]:
            accepted.append(candidate)
            continue
        rejected.append(
            {
                "branch": branch,
                "generation_rank": candidate.get("rank"),
                "canonical_precursors": canonical,
                "reason": audit["reason"],
                "deficits": audit["deficits"],
                "invalid": audit["invalid"],
            }
        )
    return accepted, rejected


class IntegrityConstrainedSingleStepExpander(SingleStepExpander):
    """Single-step expander with a new namespace and legacy raw-cache reuse."""

    def __init__(
        self,
        *args: Any,
        legacy_cache_dir: Path | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.legacy_generation_config = copy.deepcopy(self.generation_config)
        self.legacy_namespace = self.namespace
        self.legacy_cache = ExpansionCache(
            Path(legacy_cache_dir) if legacy_cache_dir is not None else self.cache.root.parent,
            self.legacy_namespace,
        )
        self.generation_config = {
            **self.legacy_generation_config,
            "candidate_integrity_filter": INTEGRITY_FILTER,
        }
        self.namespace = stable_hash(
            {
                "manifest_fingerprint": self.manifest["fingerprint"],
                "generation": self.generation_config,
            }
        )
        self.cache = ExpansionCache(self.cache.root.parent, self.namespace)
        self.filtered_cache_hits = 0
        self.legacy_raw_cache_hits = 0
        self.integrity_raw_candidates = 0
        self.integrity_rejected_candidates = 0
        self._last_integrity_audit: dict[str, Any] = {}

    def integrity_metrics(self) -> dict[str, int]:
        return {
            "filtered_cache_hits": self.filtered_cache_hits,
            "legacy_raw_cache_hits": self.legacy_raw_cache_hits,
            "raw_branch_candidates": self.integrity_raw_candidates,
            "rejected_branch_candidates": self.integrity_rejected_candidates,
        }

    def _rerank(
        self,
        product: str,
        dgta_features: dict,
        edit_candidates: list[dict],
        product_candidates: list[dict],
    ) -> list[dict]:
        filtered_edit, rejected_edit = filter_branch_candidates(
            product, "edit", edit_candidates
        )
        filtered_product, rejected_product = filter_branch_candidates(
            product, "product", product_candidates
        )
        rejected = [*rejected_edit, *rejected_product]
        raw_count = len(edit_candidates) + len(product_candidates)
        self.integrity_raw_candidates += raw_count
        self.integrity_rejected_candidates += len(rejected)
        self._last_integrity_audit = {
            "filter": INTEGRITY_FILTER,
            "raw_branch_candidates": raw_count,
            "accepted_branch_candidates": len(filtered_edit) + len(filtered_product),
            "rejected_branch_candidates": len(rejected),
            "by_branch": {
                "edit": {
                    "raw": len(edit_candidates),
                    "accepted": len(filtered_edit),
                    "rejected": len(rejected_edit),
                },
                "product": {
                    "raw": len(product_candidates),
                    "accepted": len(filtered_product),
                    "rejected": len(rejected_product),
                },
            },
            "rejections": rejected,
        }
        # The parent implementation recomputes probabilities from only the
        # surviving candidates, including branch-balanced renormalization.
        return super()._rerank(
            product,
            dgta_features,
            filtered_edit,
            filtered_product,
        )

    def _validate_legacy_raw_entry(self, canonical: str, entry: dict[str, Any]) -> None:
        if entry.get("canonical_product") != canonical:
            raise RuntimeError("Legacy raw-cache product mismatch")
        if entry.get("manifest_fingerprint") != self.manifest["fingerprint"]:
            raise RuntimeError("Legacy raw-cache manifest fingerprint mismatch")
        if entry.get("cache_namespace") != self.legacy_namespace:
            raise RuntimeError("Legacy raw-cache namespace mismatch")
        if entry.get("generation_config") != self.legacy_generation_config:
            raise RuntimeError("Legacy raw-cache generation configuration mismatch")
        branches = entry.get("branch_candidates")
        if not isinstance(branches, dict):
            raise RuntimeError("Legacy raw cache lacks branch_candidates")
        if not isinstance(branches.get("edit", []), list) or not isinstance(
            branches.get("product", []), list
        ):
            raise RuntimeError("Malformed legacy branch_candidates")
        dgta = entry.get("dgta")
        if not isinstance(dgta, dict) or not isinstance(
            dgta.get("confidence_features"), dict
        ):
            raise RuntimeError("Legacy raw cache lacks DGTA confidence features")

    def _rewrite_result_metadata(
        self, result: dict[str, Any], provenance: str
    ) -> dict[str, Any]:
        result["schema"] = "dgta-integrity-constrained-expansion-v1"
        result["cache_namespace"] = self.namespace
        result["generation_config"] = self.generation_config
        result["integrity_filter"] = copy.deepcopy(self._last_integrity_audit)
        result["cache_provenance"] = {
            "source": provenance,
            "legacy_raw_namespace": self.legacy_namespace,
            "legacy_actions_reused": False,
            "actions_rebuilt_after_filter": True,
        }
        return result

    def expand(self, product_smiles: str, force: bool = False) -> dict:
        canonical = canonical_molecule(product_smiles)
        if not canonical:
            raise ValueError(f"Invalid product SMILES: {product_smiles}")

        if not force:
            cached = self.cache.get(canonical)
            if cached is not None:
                self.cache_hits += 1
                self.filtered_cache_hits += 1
                cached["cache_hit_source"] = "filtered_cache"
                return cached

            legacy = self.legacy_cache.get(canonical)
            if legacy is not None:
                self._validate_legacy_raw_entry(canonical, legacy)
                branches = legacy["branch_candidates"]
                actions = self._rerank(
                    canonical,
                    legacy["dgta"]["confidence_features"],
                    branches.get("edit", []),
                    branches.get("product", []),
                )
                result = {
                    "schema": "dgta-integrity-constrained-expansion-v1",
                    "canonical_product": canonical,
                    "mapped_product": legacy.get("mapped_product"),
                    "manifest_fingerprint": self.manifest["fingerprint"],
                    "cache_namespace": self.namespace,
                    "generation_config": self.generation_config,
                    "dgta": legacy["dgta"],
                    "branch_candidates": branches,
                    "actions": actions,
                    "cache_hit": False,
                    "label_policy": legacy.get("label_policy"),
                }
                self._rewrite_result_metadata(result, "legacy_raw_branch_candidates")
                self.cache.put(canonical, result)
                self.cache_hits += 1
                self.legacy_raw_cache_hits += 1
                result["cache_hit"] = True
                result["cache_hit_source"] = "legacy_raw_branch_candidates"
                return result

        # A cache miss generates fresh raw branches.  The overridden _rerank
        # filters them before the parent constructs any search actions.
        result = super().expand(canonical, force=True)
        self._rewrite_result_metadata(result, "fresh_model_generation")
        result["cache_hit"] = False
        result["cache_hit_source"] = None
        self.cache.put(canonical, result)
        return result
