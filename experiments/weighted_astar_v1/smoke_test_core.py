#!/usr/bin/env python
"""Regression smoke for AND success semantics and cycle rejection."""
from __future__ import annotations

import json

from single_step_expander import canonical_molecule
from weighted_astar import WeightedAStar


def action(*precursors):
    return {
        "precursors": list(precursors),
        "sources": ["mock"],
        "rank": 1,
        "reranker_score": 0.0,
        "policy_probability": 1.0,
        "search_cost": 0.0,
    }


class MockExpander:
    def __init__(self, graph):
        self.graph = {
            canonical_molecule(key): [
                action(*(canonical_molecule(value) for value in values))
                for values in routes
            ]
            for key, routes in graph.items()
        }

    def expand(self, product):
        return {
            "canonical_product": product,
            "actions": self.graph.get(product, []),
            "cache_hit": False,
        }


def run(graph, stock, target):
    expander = MockExpander(graph)
    planner = WeightedAStar(
        expander.expand,
        {canonical_molecule(value) for value in stock},
        weight=1.0,
        max_expansions=20,
        max_expansion_requests=20,
        max_depth=5,
        time_limit_seconds=10,
    )
    return planner.search(target)


def main():
    one_step = run({"CCO": [["CC", "O"]]}, {"CC", "O"}, "CCO")
    assert one_step["success"] and one_step["route_reactions"] == 1

    two_step = run(
        {"CCO": [["CC", "N"]], "N": [["O"]]},
        {"CC", "O"},
        "CCO",
    )
    assert two_step["success"] and two_step["route_reactions"] == 2

    # One stock fragment is insufficient: every non-stock precursor must be solved.
    false_success_guard = run({"CCO": [["CC", "N"]]}, {"CC"}, "CCO")
    assert not false_success_guard["success"]

    cycle_guard = run(
        {"CCO": [["CCN"]], "CCN": [["CCO"]]},
        {"O"},
        "CCO",
    )
    assert not cycle_guard["success"]

    budget_expander = MockExpander({"CCO": [["CCN"]], "CCN": [["O"]]})
    budget_guard = WeightedAStar(
        budget_expander.expand,
        {canonical_molecule("O")},
        weight=1.0,
        max_expansions=20,
        max_expansion_requests=1,
        max_depth=None,
        time_limit_seconds=10,
    ).search("CCO")
    assert not budget_guard["success"]
    assert budget_guard["termination"] == "expansion_request_limit"
    assert budget_guard["metrics"]["expansion_requests"] == 1

    print(
        json.dumps(
            {
                "status": "PASS",
                "checks": [
                    "one_step_AND_success",
                    "two_step_AND_success",
                    "partial_stock_not_success",
                    "cycle_not_success",
                    "logical_expansion_request_budget",
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
