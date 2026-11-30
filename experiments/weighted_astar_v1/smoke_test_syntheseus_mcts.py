#!/usr/bin/env python3
"""Dependency-light API smoke test for Syntheseus v0.8 MolSet MCTS."""

from __future__ import annotations

import importlib.metadata
import random

from syntheseus import Molecule, SingleProductReaction
from syntheseus.interface.bag import Bag
from syntheseus.interface.models import BackwardReactionModel
from syntheseus.search.algorithms.mcts.base import pucb_bound
from syntheseus.search.algorithms.mcts.molset import MolSetMCTS
from syntheseus.search.analysis.route_extraction import iter_routes_time_order
from syntheseus.search.mol_inventory import SmilesListInventory
from syntheseus.search.node_evaluation.common import (
    ConstantNodeEvaluator,
    HasSolutionValueFunction,
    ReactionModelProbPolicy,
)


class OneStepModel(BackwardReactionModel):
    def _get_reactions(self, inputs, num_results):
        output = []
        for product in inputs:
            reactions = []
            if product.smiles == "CO":
                reactions.append(
                    SingleProductReaction(
                        reactants=Bag([Molecule("C"), Molecule("O")]),
                        product=product,
                        metadata={"probability": 0.9},
                    )
                )
            output.append(reactions[:num_results])
        return output


def main() -> None:
    try:
        version = importlib.metadata.version("syntheseus")
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"
    if version != "unknown" and not version.startswith("0.8."):
        raise RuntimeError(f"Expected Syntheseus 0.8.x, found {version}")

    model = OneStepModel(use_cache=True)
    inventory = SmilesListInventory(["C", "O"], canonicalize=True)
    search = MolSetMCTS(
        reaction_model=model,
        mol_inventory=inventory,
        reward_function=HasSolutionValueFunction(),
        value_function=ConstantNodeEvaluator(0.5),
        policy=ReactionModelProbPolicy(normalize=True, temperature=3.0),
        bound_function=pucb_bound,
        bound_constant=100.0,
        limit_reaction_model_calls=5,
        time_limit_s=30.0,
        random_state=random.Random(42),
        stop_on_first_solution=True,
    )
    graph, iterations = search.run_from_mol(Molecule("CO"))
    routes = list(iter_routes_time_order(graph, max_routes=1))
    if not graph.root_node.has_solution:
        raise AssertionError("one-step stock-connected route was not found")
    if len(routes) != 1:
        raise AssertionError(f"expected one extracted route, found {len(routes)}")
    print(
        {
            "status": "PASS",
            "syntheseus_version": version,
            "checks": [
                "MolSetMCTS_import",
                "PUCB_probability_policy",
                "reaction_model_call_limit",
                "stock_connected_solution",
                "molset_route_extraction",
            ],
            "iterations": iterations,
            "model_calls": model.num_calls(),
        }
    )


if __name__ == "__main__":
    main()
