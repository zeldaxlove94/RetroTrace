#!/usr/bin/env python3
"""Explicit post-hoc contraction of stock-spectator self-expansions.

This helper is separate from the frozen Phase-42 v1 analyzer. It never changes
search outputs, candidate filtering, logical requests or success flags. Its
output is a proposed finite route witness, which MUST pass independent replay.
"""
from __future__ import annotations


def partition_stock_spectator_self_steps(actions: list[dict], stock: set[str]):
    """Classify A -> A (+ stock-only spectators), with A occurring exactly once.

    Excluding such an edge from a route witness removes a demand-preserving
    expansion, not a productive synthetic transformation. This function alone
    does not prove success. The retained reactions must still reconstruct into
    a connected, acyclic, fully stock-terminated route. No non-stock precursor
    may be dropped, and A -> A + B with non-stock B remains untouched.
    """
    retained, excluded = [], []
    for action in actions:
        product = action["product"]
        precursors = action["precursors"]
        extras = [value for value in precursors if value != product]
        if precursors.count(product) == 1 and all(value in stock for value in extras):
            excluded.append({"original_step": action["step"], "action": action,
                             "classification": "exact_identity" if not extras else "self_with_stock_only_spectators",
                             "stock_spectators": extras})
        else:
            retained.append(action)
    return retained, excluded
