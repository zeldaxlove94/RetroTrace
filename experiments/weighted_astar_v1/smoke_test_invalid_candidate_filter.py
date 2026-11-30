#!/usr/bin/env python3
"""Regression test: one invalid generated candidate must not abort a shard."""
from __future__ import annotations

import single_step_expander as module


FEATURES = {
    "components": 1.0,
    "atoms": 3.0,
    "heavy_atoms": 3.0,
    "bonds": 2.0,
    "rings": 0.0,
    "aromatic_atoms": 0.0,
    "hetero_atoms": 1.0,
    "formal_charge": 0.0,
    "absolute_formal_charge": 0.0,
    "radical_electrons": 0.0,
    "molecular_weight": 46.0,
}


def candidate(canonical: str, rank: int, score: float) -> dict:
    return {
        "canonical": canonical,
        "rank": rank,
        "sequence_score": score,
        "sum_logprob": score,
        "mean_logprob": score,
        "output_tokens": 1,
    }


def main() -> None:
    original = module.mol_features

    def fake_mol_features(smiles: str) -> dict[str, float]:
        if smiles == "INVALID_ROUND_TRIP":
            raise ValueError("synthetic RDKit round-trip failure")
        return dict(FEATURES)

    module.mol_features = fake_mol_features
    try:
        expander = object.__new__(module.SingleStepExpander)
        expander.feature_names = None
        expander.ranking_mode = "generator_score"
        expander.probability_mode = "branch_balanced"
        expander.branch_mode = "dual"
        actions = expander._rerank(
            "PRODUCT",
            {},
            [candidate("INVALID_ROUND_TRIP", 1, 0.0)],
            [candidate("VALID", 1, 0.0)],
        )
        assert len(actions) == 1
        assert actions[0]["canonical_precursors"] == "VALID"
        assert abs(actions[0]["policy_probability"] - 1.0) < 1e-7
    finally:
        module.mol_features = original
    print(
        {
            "status": "PASS",
            "checks": [
                "invalid_candidate_rejected",
                "valid_candidate_retained",
                "probability_renormalized",
            ],
        }
    )


if __name__ == "__main__":
    main()
