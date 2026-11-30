#!/usr/bin/env python3
"""Expose the frozen DGTA single-step expander as a Syntheseus model."""

from __future__ import annotations

import math
from typing import Any

from syntheseus import Molecule, SingleProductReaction
from syntheseus.interface.bag import Bag
from syntheseus.interface.models import BackwardReactionModel


def optional_finite_float(value: Any) -> float | None:
    """Return a finite float, preserving missing scores as ``None``."""

    if value is None:
        return None
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    return converted if math.isfinite(converted) else None


class DGTABackwardReactionModel(BackwardReactionModel):
    """Convert ranked precursor sets into complete Syntheseus AND reactions."""

    def __init__(self, expander: Any, **kwargs: Any):
        super().__init__(**kwargs)
        self.expander = expander

    def _get_reactions(
        self, inputs: list[Molecule], num_results: int
    ) -> list[list[SingleProductReaction]]:
        outputs: list[list[SingleProductReaction]] = []
        for product in inputs:
            expansion = self.expander.expand(product.smiles)
            reactions: list[SingleProductReaction] = []
            for action in expansion.get("actions", []):
                precursor_smiles = action.get("precursors", [])
                if not precursor_smiles:
                    continue
                probability = float(action.get("policy_probability", 0.0))
                if not math.isfinite(probability) or probability <= 0.0:
                    continue
                search_cost = float(
                    action.get("search_cost", -math.log(max(probability, 1e-12)))
                )
                if not math.isfinite(search_cost):
                    continue
                reranker_score = optional_finite_float(
                    action.get("reranker_score")
                )
                generator_policy_score = optional_finite_float(
                    action.get("generator_policy_score")
                )
                ranking_score = (
                    reranker_score
                    if reranker_score is not None
                    else generator_policy_score
                )
                reactants = Bag([Molecule(smiles) for smiles in precursor_smiles])
                sources = [str(value) for value in action.get("sources", [])]
                reactions.append(
                    SingleProductReaction(
                        reactants=reactants,
                        product=product,
                        metadata={
                            "probability": probability,
                            "log_probability": -search_cost,
                            "score": (
                                ranking_score if ranking_score is not None else 0.0
                            ),
                            "ranking_mode": action.get(
                                "ranking_mode", "learned_reranker"
                            ),
                            "reranker_score": reranker_score,
                            "generator_policy_score": generator_policy_score,
                            "source": "+".join(sources),
                            "sources": sources,
                            "candidate_rank": int(action.get("rank", len(reactions) + 1)),
                            "probability_mode": action.get(
                                "policy_probability_mode", "global_softmax"
                            ),
                            "probability_components": action.get(
                                "policy_probability_components", {}
                            ),
                            "active_branch_weights": action.get(
                                "active_branch_weights", {}
                            ),
                            "canonical_precursors": action.get(
                                "canonical_precursors", ".".join(precursor_smiles)
                            ),
                            "manifest_fingerprint": expansion.get(
                                "manifest_fingerprint"
                            ),
                            "cache_namespace": expansion.get("cache_namespace"),
                        },
                    )
                )
                if len(reactions) >= num_results:
                    break
            outputs.append(reactions)
        return outputs

    @property
    def dgta_model_calls(self) -> int:
        return int(getattr(self.expander, "model_calls", 0))

    @property
    def dgta_cache_hits(self) -> int:
        return int(getattr(self.expander, "cache_hits", 0))
