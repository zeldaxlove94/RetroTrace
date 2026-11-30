#!/usr/bin/env python3
"""Small regression test for Phase-28 molecule-tree route metrics."""

import sys
import types
import json
from pathlib import Path


try:
    from rdkit import Chem as _unused_chem  # noqa: F401
except ModuleNotFoundError:
    class _Atom:
        def SetAtomMapNum(self, _value: int) -> None:
            return None

    class _Mol:
        def __init__(self, smiles: str):
            self.smiles = smiles

        def GetAtoms(self):
            return []

    fake_chem = types.SimpleNamespace(
        MolFromSmiles=lambda smiles: _Mol(smiles) if smiles else None,
        MolToSmiles=lambda mol, **_kwargs: mol.smiles,
    )
    sys.modules["rdkit"] = types.SimpleNamespace(Chem=fake_chem)

from analyze_confirm500_route_quality import (
    actions_from_detail,
    build_tree,
    dice,
    partition_identity_actions,
    tree_stats,
)


def main() -> None:
    target = "CCO"
    actions = [
        {"product": "CCO", "reactants": ["CC=O", "[H][H]"]},
        {"product": "CC=O", "reactants": ["CC(=O)Cl", "O"]},
    ]
    stock = {"[H][H]", "CC(=O)Cl", "O"}
    tree = build_tree(target, actions, stock)
    stats = tree_stats(tree)
    assert stats["reaction_count"] == 2
    assert stats["lrr"] == 2
    assert stats["nleaves"] == 3
    assert stats["leaves"] == stock
    assert dice(stats["leaves"], stats["leaves"]) == 1.0

    weighted = {
        "result": {
            "success": True,
            "route": [
                {"product": "CCO", "precursors": ["CC=O", "[H][H]"]},
                {"product": "CC=O", "precursors": ["CC(=O)Cl", "O"]},
            ],
        }
    }
    assert actions_from_detail(weighted, "weighted") == actions

    syntheseus = {
        "result": {
            "success": True,
            "first_route": {
                "all_terminal_molecules_in_stock": True,
                "reactions": [
                    {"product": "CCO", "reactants": ["CC=O", "[H][H]"]},
                    {"product": "CC=O", "reactants": ["CC(=O)Cl", "O"]},
                ],
            },
        }
    }
    assert actions_from_detail(syntheseus, "mcts") == actions

    unordered = build_tree(
        target,
        list(reversed(actions)),
        stock,
        replay_mode="unordered_reaction_edges",
    )
    unordered_stats = tree_stats(unordered)
    assert unordered_stats["reaction_count"] == 2
    assert unordered_stats["lrr"] == 2

    unordered_molset = build_tree(
        target,
        list(reversed(actions)),
        stock,
        replay_mode="unordered_molset_edges",
    )
    assert tree_stats(unordered_molset)["reaction_count"] == 2

    try:
        build_tree(
            target,
            actions + [{"product": "N", "reactants": ["[NH2-]"]}],
            stock,
        )
    except RuntimeError as exc:
        assert "absent from the current frontier" in str(exc)
    else:
        raise AssertionError("Disconnected route was not rejected")

    # The same molecule can be solved, reintroduced by another branch, and
    # then solved through another action. This is valid under ordered
    # AND-state replay and caused the original Phase-28 server failure.
    repeated = build_tree(
        "CCO",
        [
            {"product": "CCO", "reactants": ["CC=O", "N"]},
            {"product": "CC=O", "reactants": ["CC(=O)Cl", "O"]},
            {"product": "N", "reactants": ["CC=O", "Cl"]},
            {"product": "CC=O", "reactants": ["C=C=O", "[H][H]"]},
        ],
        {"CC(=O)Cl", "O", "Cl", "C=C=O", "[H][H]"},
    )
    repeated_stats = tree_stats(repeated)
    assert repeated_stats["reaction_count"] == 4
    assert repeated_stats["lrr"] == 3

    # Exact regression fixture from the Phase-28 failure. Syntheseus exported
    # one canonical self-loop plus 15 chemical edges in an unordered set.
    fixture_path = (
        Path(__file__).resolve().parent
        / "testdata"
        / "paroutes-n5-01156.identity_cycle.json"
    )
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    fixture_actions = actions_from_detail(fixture, "retrostar")
    assert fixture_actions is not None
    retained, ignored = partition_identity_actions(fixture_actions)
    assert len(fixture_actions) == 16
    assert len(retained) == 15
    assert len(ignored) == 1
    assert ignored[0]["reactants"] == [ignored[0]["product"]]
    fixture_route = fixture["result"]["first_route"]
    fixture_stock = set(fixture_route["terminal_molecules"])
    fixture_tree = build_tree(
        fixture["target"]["product_smiles"],
        retained,
        fixture_stock,
        replay_mode="unordered_reaction_edges",
    )
    fixture_stats = tree_stats(fixture_tree)
    assert fixture_stats["reaction_count"] == 15
    assert fixture_stats["leaves"] == fixture_stock

    print(
        {
            "status": "PASS",
            "checks": [
                "weighted_route_parse",
                "syntheseus_route_parse",
                "unordered_syntheseus_edge_reconstruction",
                "unordered_molset_edge_reconstruction",
                "tree_export",
                "lrr_and_leaf_metrics",
                "reintroduced_product_with_different_action",
                "real_retrostar_identity_self_loop_audit",
                "disconnected_route_rejection",
            ],
        }
    )


if __name__ == "__main__":
    main()
