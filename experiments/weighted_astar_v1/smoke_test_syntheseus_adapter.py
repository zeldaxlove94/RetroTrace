#!/usr/bin/env python3
"""CPU-only contract test for the DGTA-to-Syntheseus adapter."""

from __future__ import annotations

from syntheseus import Molecule

from syntheseus_adapter import DGTABackwardReactionModel


class FakeExpander:
    model_calls = 0
    cache_hits = 0

    def expand(self, product_smiles: str) -> dict:
        self.model_calls += 1
        return {
            "manifest_fingerprint": "fake-manifest",
            "cache_namespace": "fake-cache",
            "actions": [
                {
                    "precursors": ["CCO", "O=C=O"],
                    "canonical_precursors": "CCO.O=C=O",
                    "sources": ["edit", "product"],
                    "rank": 1,
                    "ranking_mode": "generator_score",
                    "reranker_score": None,
                    "generator_policy_score": -0.25,
                    "policy_probability": 0.8,
                    "search_cost": 0.2231435513142097,
                },
                {
                    "precursors": ["CC=O"],
                    "canonical_precursors": "CC=O",
                    "sources": ["product"],
                    "rank": 2,
                    "reranker_score": 0.5,
                    "policy_probability": 0.2,
                    "search_cost": 1.6094379124341003,
                },
            ],
        }


def main() -> None:
    expander = FakeExpander()
    model = DGTABackwardReactionModel(expander=expander, use_cache=False)
    product = Molecule("CC(=O)OCC")
    results = model([product], num_results=1)
    assert len(results) == 1
    assert len(results[0]) == 1
    reaction = results[0][0]
    assert reaction.product == product
    assert len(reaction.reactants) == 2
    assert reaction.metadata["probability"] == 0.8
    assert reaction.metadata["source"] == "edit+product"
    assert reaction.metadata["candidate_rank"] == 1
    assert reaction.metadata["ranking_mode"] == "generator_score"
    assert reaction.metadata["reranker_score"] is None
    assert reaction.metadata["generator_policy_score"] == -0.25
    assert reaction.metadata["score"] == -0.25
    assert expander.model_calls == 1
    print(
        {
            "status": "PASS",
            "checks": [
                "adapter_import",
                "complete_AND_reactant_set",
                "num_results_limit",
                "probability_metadata",
                "source_metadata",
                "nullable_reranker_score",
                "generator_score_metadata",
            ],
        }
    )


if __name__ == "__main__":
    main()
