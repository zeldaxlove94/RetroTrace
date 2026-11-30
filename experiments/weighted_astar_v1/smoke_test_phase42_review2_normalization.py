#!/usr/bin/env python3
"""Focused regressions for the disclosed route-witness contraction policy."""
import unittest
from phase42_review2_normalization import partition_stock_spectator_self_steps as partition
from phase42_route_tree_helpers import build_tree, tree_stats


def action(step, product, precursors):
    return {"step": step, "product": product, "precursors": precursors, "sources": ["edit"]}


def replay(retained, stock):
    return build_tree("CCO", [{"product": a["product"], "reactants": a["precursors"]} for a in retained],
                      stock, replay_mode="unordered_reaction_edges")


class NormalizationTests(unittest.TestCase):
    def test_stock_spectator_self_step_contracts_only_with_real_witness(self):
        original = [action(1, "CCO", ["CCO", "O"]), action(2, "CCO", ["CC=O"])]
        retained, excluded = partition(original, {"O", "CC=O"})
        self.assertEqual(excluded[0]["original_step"], 1)
        self.assertEqual(len(retained), 1)
        self.assertEqual(tree_stats(replay(retained, {"O", "CC=O"}))["leaves"], {"CC=O"})
        self.assertEqual(original[0]["precursors"], ["CCO", "O"])

    def test_self_step_alone_does_not_prove_success(self):
        retained, _ = partition([action(1, "CCO", ["CCO", "O"])], {"O"})
        with self.assertRaises(RuntimeError):
            replay(retained, {"O"})

    def test_nonstock_spectator_is_never_removed(self):
        original = [action(1, "CCO", ["CCO", "O"]), action(2, "CCO", ["CC=O"])]
        retained, excluded = partition(original, {"CC=O"})
        self.assertEqual(retained, original)
        self.assertEqual(excluded, [])
        with self.assertRaises(RuntimeError):
            replay(retained, {"CC=O"})

    def test_multiple_parent_copies_are_never_collapsed(self):
        original = [action(1, "CCO", ["CCO", "CCO", "O"])]
        self.assertEqual(partition(original, {"O"}), (original, []))

    def test_productive_steps_and_existing_strict_identity_policy(self):
        original = [action(1, "CCO", ["CC=O"]), action(2, "CCO", ["CCO"])]
        kept, removed = partition(original, {"CC=O"})
        self.assertEqual(kept, original[:1])
        self.assertEqual(removed[0]["classification"], "exact_identity")

    def test_longer_product_cycle_is_not_normalized(self):
        original = [action(1, "CCO", ["CC=O"]), action(2, "CC=O", ["CCO"])]
        self.assertEqual(partition(original, set()), (original, []))
        with self.assertRaises(RuntimeError):
            replay(original, set())


if __name__ == "__main__":
    unittest.main(verbosity=2)
