#!/usr/bin/env python
"""AND-state Weighted A* core for retrosynthetic route search."""
from __future__ import annotations

import csv
import heapq
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from rdkit import Chem

from single_step_expander import canonical_molecule


def load_stock(path: Path) -> tuple[set[str], dict]:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        stock = set()
        blank = 0
        seen = 0
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None or "mol" not in reader.fieldnames:
                raise RuntimeError(
                    f"CSV stock must contain a 'mol' column: {path}; "
                    f"found {reader.fieldnames!r}"
                )
            for row in reader:
                seen += 1
                value = (row.get("mol") or "").strip()
                if value:
                    stock.add(value)
                else:
                    blank += 1
        if not stock:
            raise RuntimeError(f"No valid molecules in stock: {path}")
        return stock, {
            "path": str(path),
            "lines": seen,
            "unique_canonical": len(stock),
            "invalid": blank,
            "format": "published_csv_raw_canonical",
            "smiles_column": "mol",
        }

    stock = set()
    invalid = 0
    seen = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            value = line.strip()
            if not value:
                continue
            seen += 1
            canonical = canonical_molecule(value)
            if canonical:
                stock.add(canonical)
            else:
                invalid += 1
    if not stock:
        raise RuntimeError(f"No valid molecules in stock: {path}")
    return stock, {
        "path": str(path),
        "lines": seen,
        "unique_canonical": len(stock),
        "invalid": invalid,
    }


def molecule_complexity(smiles: str) -> float:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 1000.0
    heavy = mol.GetNumHeavyAtoms()
    rings = mol.GetRingInfo().NumRings()
    stereo = sum(
        atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
        for atom in mol.GetAtoms()
    )
    return max(1.0, heavy / 12.0 + rings * 0.35 + stereo * 0.15)


def canonical_state(values: dict[str, int]) -> tuple[tuple[str, int], ...]:
    return tuple(sorted((smiles, int(depth)) for smiles, depth in values.items()))


@dataclass
class SearchNode:
    node_id: int
    state: tuple[tuple[str, int], ...]
    g: float
    h: float
    reactions: int
    parent_id: int | None
    action: dict | None
    lineages: dict[str, frozenset[str]]


class WeightedAStar:
    def __init__(
        self,
        expand: Callable[[str], dict],
        stock: set[str],
        weight: float = 1.5,
        step_penalty: float = 0.0,
        max_expansions: int = 300,
        max_expansion_requests: int | None = None,
        max_model_calls: int | None = None,
        max_depth: int | None = None,
        time_limit_seconds: float = 300.0,
        heuristic: str = "complexity",
    ):
        if weight < 0 or step_penalty < 0:
            raise ValueError("weight and step_penalty must be non-negative")
        if heuristic not in ("zero", "complexity"):
            raise ValueError("heuristic must be zero or complexity")
        self.expand_one = expand
        self.stock = stock
        self.weight = float(weight)
        self.step_penalty = float(step_penalty)
        self.max_expansions = int(max_expansions)
        if max_expansion_requests is None:
            max_expansion_requests = (
                max_model_calls if max_model_calls is not None else max_expansions
            )
        elif max_model_calls is not None and max_model_calls != max_expansion_requests:
            raise ValueError(
                "max_model_calls is a legacy alias and must match "
                "max_expansion_requests when both are provided"
            )
        if max_expansion_requests <= 0 or self.max_expansions <= 0:
            raise ValueError("search budgets must be positive")
        if max_depth is not None and max_depth <= 0:
            raise ValueError("max_depth must be positive or None")
        self.max_expansion_requests = int(max_expansion_requests)
        self.max_depth = int(max_depth) if max_depth is not None else None
        self.time_limit_seconds = float(time_limit_seconds)
        self.heuristic_name = heuristic

    def _heuristic(self, state: tuple[tuple[str, int], ...]) -> float:
        if self.heuristic_name == "zero":
            return 0.0
        return sum(molecule_complexity(smiles) for smiles, _ in state)

    def _choose_product(self, state: tuple[tuple[str, int], ...]) -> tuple[str, int]:
        return max(state, key=lambda item: (molecule_complexity(item[0]), item[0]))

    def _route(self, nodes: dict[int, SearchNode], node: SearchNode) -> list[dict]:
        route = []
        current = node
        while current.parent_id is not None:
            route.append(current.action)
            current = nodes[current.parent_id]
        route.reverse()
        return route

    def search(self, target_smiles: str) -> dict:
        start_time = time.monotonic()
        target = canonical_molecule(target_smiles)
        if not target:
            raise ValueError(f"Invalid target SMILES: {target_smiles}")
        if target in self.stock:
            return {
                "success": True,
                "termination": "target_in_stock",
                "target": target,
                "route": [],
                "route_reactions": 0,
                "route_cost": 0.0,
                "metrics": {
                    "expanded_states": 0,
                    "expansion_requests": 0,
                    "generated_states": 1,
                    "model_calls": 0,
                    "expander_cache_misses": 0,
                    "cache_hits": 0,
                    "elapsed_seconds": time.monotonic() - start_time,
                },
            }

        root_state = ((target, 0),)
        root = SearchNode(
            0,
            root_state,
            0.0,
            self._heuristic(root_state),
            0,
            None,
            None,
            {target: frozenset({target})},
        )
        nodes = {0: root}
        best_g = {root_state: 0.0}
        queue = [(root.g + self.weight * root.h, root.g, 0, root.node_id)]
        serial = 0
        expanded = generated = 0
        expansion_requests = cache_misses = cache_hits = 0
        dead_ends = rejected_cycles = rejected_depth = 0
        best_partial = root
        termination = "frontier_exhausted"

        while queue:
            elapsed = time.monotonic() - start_time
            if elapsed >= self.time_limit_seconds:
                termination = "time_limit"
                break
            if expanded >= self.max_expansions:
                termination = "expansion_limit"
                break
            _, queued_g, _, node_id = heapq.heappop(queue)
            node = nodes[node_id]
            if queued_g > best_g.get(node.state, math.inf) + 1e-12:
                continue
            if not node.state:
                termination = "success"
                return self._result(
                    True,
                    termination,
                    target,
                    nodes,
                    node,
                    expanded,
                    generated,
                    expansion_requests,
                    cache_misses,
                    cache_hits,
                    dead_ends,
                    rejected_cycles,
                    rejected_depth,
                    start_time,
                )
            if expansion_requests >= self.max_expansion_requests:
                termination = "expansion_request_limit"
                break

            product, product_depth = self._choose_product(node.state)
            expansion = self.expand_one(product)
            expanded += 1
            expansion_requests += 1
            if expansion.get("cache_hit"):
                cache_hits += 1
            else:
                cache_misses += 1
            actions = expansion.get("actions", [])
            if not actions:
                dead_ends += 1
                continue

            produced_child = False
            for action in actions:
                precursors = [
                    canonical_molecule(value) for value in action.get("precursors", [])
                ]
                if not precursors or any(not value for value in precursors):
                    continue
                product_lineage = node.lineages.get(product, frozenset({product}))
                if any(precursor in product_lineage for precursor in precursors):
                    rejected_cycles += 1
                    continue
                precursor_depth = product_depth + 1
                if self.max_depth is not None and precursor_depth > self.max_depth:
                    rejected_depth += 1
                    continue
                state_map = {smiles: depth for smiles, depth in node.state}
                state_map.pop(product)
                child_lineages = dict(node.lineages)
                child_lineages.pop(product, None)
                for precursor in precursors:
                    if precursor in self.stock:
                        continue
                    state_map[precursor] = max(
                        state_map.get(precursor, 0), precursor_depth
                    )
                    lineage = frozenset((*product_lineage, precursor))
                    child_lineages[precursor] = (
                        child_lineages.get(precursor, frozenset()) | lineage
                    )
                child_state = canonical_state(state_map)
                if child_state == node.state:
                    rejected_cycles += 1
                    continue
                action_cost = self.step_penalty + float(action.get("search_cost", 0.0))
                child_g = node.g + action_cost
                if child_g >= best_g.get(child_state, math.inf) - 1e-12:
                    continue
                child_h = self._heuristic(child_state)
                serial += 1
                child = SearchNode(
                    node_id=serial,
                    state=child_state,
                    g=child_g,
                    h=child_h,
                    reactions=node.reactions + 1,
                    parent_id=node.node_id,
                    action={
                        "product": product,
                        "product_depth": product_depth,
                        "precursors": precursors,
                        "precursors_in_stock": [p for p in precursors if p in self.stock],
                        "sources": action.get("sources", []),
                        "candidate_rank": action.get("rank"),
                        "reranker_score": action.get("reranker_score"),
                        "policy_probability": action.get("policy_probability"),
                        "policy_probability_mode": action.get(
                            "policy_probability_mode"
                        ),
                        "policy_probability_components": action.get(
                            "policy_probability_components", {}
                        ),
                        "action_cost": action_cost,
                    },
                    lineages=child_lineages,
                )
                nodes[serial] = child
                best_g[child_state] = child_g
                heapq.heappush(
                    queue,
                    (child_g + self.weight * child_h, child_g, serial, serial),
                )
                generated += 1
                produced_child = True
                if (len(child.state), child.h, child.g) < (
                    len(best_partial.state),
                    best_partial.h,
                    best_partial.g,
                ):
                    best_partial = child
                if not child.state:
                    return self._result(
                        True,
                        "success",
                        target,
                        nodes,
                        child,
                        expanded,
                        generated,
                        expansion_requests,
                        cache_misses,
                        cache_hits,
                        dead_ends,
                        rejected_cycles,
                        rejected_depth,
                        start_time,
                    )
            if not produced_child:
                dead_ends += 1

        return self._result(
            False,
            termination,
            target,
            nodes,
            best_partial,
            expanded,
            generated,
            expansion_requests,
            cache_misses,
            cache_hits,
            dead_ends,
            rejected_cycles,
            rejected_depth,
            start_time,
        )

    def _result(
        self,
        success,
        termination,
        target,
        nodes,
        final_node,
        expanded,
        generated,
        expansion_requests,
        cache_misses,
        cache_hits,
        dead_ends,
        rejected_cycles,
        rejected_depth,
        start_time,
    ):
        return {
            "success": bool(success),
            "termination": termination,
            "target": target,
            "route": self._route(nodes, final_node),
            "route_reactions": final_node.reactions,
            "route_cost": final_node.g,
            "remaining_unsolved": [smiles for smiles, _ in final_node.state],
            "metrics": {
                "expanded_states": expanded,
                "expansion_requests": expansion_requests,
                "generated_states": generated + 1,
                "model_calls": cache_misses,
                "expander_cache_misses": cache_misses,
                "cache_hits": cache_hits,
                "dead_ends": dead_ends,
                "rejected_cycles": rejected_cycles,
                "rejected_depth": rejected_depth,
                "elapsed_seconds": time.monotonic() - start_time,
            },
            "search_config": {
                "weight": self.weight,
                "step_penalty": self.step_penalty,
                "heuristic": self.heuristic_name,
                "max_expansions": self.max_expansions,
                "max_expansion_requests": self.max_expansion_requests,
                "max_depth": self.max_depth,
                "time_limit_seconds": self.time_limit_seconds,
            },
        }
