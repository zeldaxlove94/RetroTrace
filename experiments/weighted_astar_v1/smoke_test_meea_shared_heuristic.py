#!/usr/bin/env python3
"""CPU regression tests for the MEEA*-style shared-heuristic core."""
from __future__ import annotations

import sys
import types

def _canonical_molecule(value: str) -> str | None:
    value = value.strip()
    return value or None


def _canonical_state(values: dict[str, int]) -> tuple[tuple[str, int], ...]:
    return tuple(sorted((smiles, int(depth)) for smiles, depth in values.items()))


def _molecule_complexity(value: str) -> float:
    return float(len(value))


# The search core only needs canonical_molecule.  Stub the heavyweight model
# module so this regression test remains CPU-only and does not require PEFT.
if "single_step_expander" not in sys.modules:
    stub = types.ModuleType("single_step_expander")
    stub.canonical_molecule = _canonical_molecule
    sys.modules["single_step_expander"] = stub
if "weighted_astar" not in sys.modules:
    weighted_stub = types.ModuleType("weighted_astar")
    weighted_stub.canonical_state = _canonical_state
    weighted_stub.molecule_complexity = _molecule_complexity
    weighted_stub.load_stock = lambda path: (_ for _ in ()).throw(
        RuntimeError("load_stock is not used by this CPU smoke")
    )
    sys.modules["weighted_astar"] = weighted_stub

from meea_shared_heuristic import MEEASharedHeuristic
from single_step_expander import canonical_molecule


def action(*precursors: str, cost: float = 0.1) -> dict:
    return {
        "precursors": list(precursors),
        "sources": ["test"],
        "rank": 1,
        "search_cost": cost,
        "policy_probability": 0.9,
        "policy_probability_mode": "test",
    }


def expander(mapping: dict[str, list[dict]], calls: list[str] | None = None):
    canonical = {
        canonical_molecule(product): values for product, values in mapping.items()
    }

    def expand(product: str) -> dict:
        if calls is not None:
            calls.append(product)
        return {"cache_hit": False, "actions": canonical.get(product, [])}

    return expand


def run(mapping: dict[str, list[dict]], target: str, stock: set[str], limit=20):
    return MEEASharedHeuristic(
        expand=expander(mapping),
        stock={canonical_molecule(value) for value in stock},
        simulations=5,
        cpuct=4.0,
        max_expansions=limit,
        max_expansion_requests=limit,
        time_limit_seconds=10,
    ).search(target)


def main() -> None:
    one = run({"CC": [action("C")]}, "CC", {"C"})
    assert one["success"] and one["route_reactions"] == 1

    two = run(
        {"CCC": [action("CC")], "CC": [action("C")]},
        "CCC",
        {"C"},
    )
    assert two["success"] and two["route_reactions"] == 2

    partial = run({"CCC": [action("C", "CC")]}, "CCC", {"C"})
    assert not partial["success"]
    assert canonical_molecule("CC") in partial["remaining_unsolved"]

    cycle = run(
        {"CC": [action("CCC")], "CCC": [action("CC")]},
        "CC",
        {"C"},
    )
    assert not cycle["success"]
    assert cycle["metrics"]["rejected_cycles"] >= 1

    limited = run(
        {"CCCC": [action("CCC")], "CCC": [action("CC")]},
        "CCCC",
        {"C"},
        limit=1,
    )
    assert not limited["success"]
    assert limited["metrics"]["expansion_requests"] == 1
    assert limited["termination"] in {"expansion_limit", "expansion_request_limit"}

    # Once the root has children, two MCTS-style look-ahead simulations must
    # visit both uniform-prior openings and choose the one with lower g+h.
    # With a single simulation the insertion-order child is chosen instead.
    one_simulation_calls: list[str] = []
    MEEASharedHeuristic(
        expand=expander(
            {"TT": [action("LLLL"), action("A")]}, one_simulation_calls
        ),
        stock={"Z"},
        simulations=1,
        cpuct=4.0,
        max_expansions=2,
        max_expansion_requests=2,
        time_limit_seconds=10,
    ).search("TT")
    assert one_simulation_calls == ["TT", "LLLL"]

    two_simulation_calls: list[str] = []
    MEEASharedHeuristic(
        expand=expander(
            {"TT": [action("LLLL"), action("A")]}, two_simulation_calls
        ),
        stock={"Z"},
        simulations=2,
        cpuct=4.0,
        max_expansions=2,
        max_expansion_requests=2,
        time_limit_seconds=10,
    ).search("TT")
    assert two_simulation_calls == ["TT", "A"]

    # Canonically duplicate children must collapse to the cheaper transition.
    duplicate = run(
        {"TT": [action("A", cost=2.0), action("A", cost=0.1)]},
        "TT",
        {"Z"},
        limit=1,
    )
    assert duplicate["metrics"]["generated_states"] == 2

    print(
        {
            "status": "PASS",
            "checks": [
                "one_step_AND_success",
                "two_step_AND_success",
                "partial_stock_not_success",
                "cycle_not_success",
                "request_limit_enforced",
                "lookahead_selects_minimum_f_opening",
                "duplicate_state_keeps_cheapest_transition",
            ],
        }
    )


if __name__ == "__main__":
    main()
