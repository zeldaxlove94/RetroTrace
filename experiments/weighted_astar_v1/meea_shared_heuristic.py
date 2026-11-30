#!/usr/bin/env python3
"""MEEA*-style AND-state search with the project's shared heuristic.

This is a controlled adaptation of the MEEA* node-selection rule.  It does not
load the path-consistency value model from MEEA*-PC and must not be reported as
a reproduction of MEEA*-PC.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from single_step_expander import canonical_molecule
from weighted_astar import canonical_state, load_stock, molecule_complexity

__all__ = ["MEEASharedHeuristic", "load_stock"]


class MinMaxStats:
    def __init__(self) -> None:
        self.minimum = math.inf
        self.maximum = -math.inf

    def update(self, value: float) -> None:
        self.minimum = min(self.minimum, float(value))
        self.maximum = max(self.maximum, float(value))

    def normalize(self, value: float) -> float:
        if self.maximum > self.minimum:
            return (float(value) - self.minimum) / (self.maximum - self.minimum)
        return float(value)


@dataclass
class MEEANode:
    node_id: int
    state: tuple[tuple[str, int], ...]
    g: float
    h: float
    reactions: int
    parent_id: int | None
    action: dict | None
    lineages: dict[str, frozenset[str]]
    prior: float = 1.0
    visits: int = 0
    expanded: bool = False
    active: bool = True
    children: list[int] = field(default_factory=list)
    f_backups: list[float] = field(default_factory=list)

    @property
    def f(self) -> float:
        return self.g + self.h


class MEEASharedHeuristic:
    """MEEA*-style look-ahead over the same AND states used by Weighted A*."""

    def __init__(
        self,
        expand: Callable[[str], dict],
        stock: set[str],
        simulations: int = 100,
        cpuct: float = 4.0,
        step_penalty: float = 0.0,
        max_expansions: int = 100,
        max_expansion_requests: int = 100,
        max_depth: int | None = None,
        time_limit_seconds: float = 300.0,
        heuristic: str = "complexity",
    ) -> None:
        if simulations <= 0 or cpuct < 0:
            raise ValueError("simulations must be positive and cpuct non-negative")
        if step_penalty < 0:
            raise ValueError("step_penalty must be non-negative")
        if max_expansions <= 0 or max_expansion_requests <= 0:
            raise ValueError("search budgets must be positive")
        if max_depth is not None and max_depth <= 0:
            raise ValueError("max_depth must be positive or None")
        if heuristic not in ("zero", "complexity"):
            raise ValueError("heuristic must be zero or complexity")
        self.expand_one = expand
        self.stock = stock
        self.simulations = int(simulations)
        self.cpuct = float(cpuct)
        self.step_penalty = float(step_penalty)
        self.max_expansions = int(max_expansions)
        self.max_expansion_requests = int(max_expansion_requests)
        self.max_depth = int(max_depth) if max_depth is not None else None
        self.time_limit_seconds = float(time_limit_seconds)
        self.heuristic_name = heuristic
        self.min_max = MinMaxStats()

    def _heuristic(self, state: tuple[tuple[str, int], ...]) -> float:
        if self.heuristic_name == "zero":
            return 0.0
        return sum(molecule_complexity(smiles) for smiles, _ in state)

    @staticmethod
    def _choose_product(state: tuple[tuple[str, int], ...]) -> tuple[str, int]:
        # Match the frozen Weighted A* product-selection rule so node selection
        # is the intended algorithmic difference.
        return max(state, key=lambda item: (molecule_complexity(item[0]), item[0]))

    @staticmethod
    def _route(nodes: dict[int, MEEANode], node: MEEANode) -> list[dict]:
        route: list[dict] = []
        current = node
        while current.parent_id is not None:
            assert current.action is not None
            route.append(current.action)
            current = nodes[current.parent_id]
        route.reverse()
        return route

    def _child_score(self, parent: MEEANode, child: MEEANode) -> float:
        if child.f_backups:
            normalized = [self.min_max.normalize(value) for value in child.f_backups]
            q_value = 1.0 - sum(normalized) / len(normalized)
        else:
            q_value = 0.0
        exploration = (
            self.cpuct
            * math.sqrt(max(parent.visits, 0))
            * child.prior
            / (child.visits + 1)
        )
        return q_value + exploration

    def _select_leaf(
        self, nodes: dict[int, MEEANode], root: MEEANode
    ) -> MEEANode | None:
        current = root
        while current.active:
            current.visits += 1
            if not current.expanded:
                return current
            children = [nodes[node_id] for node_id in current.children]
            selectable = [child for child in children if child.active]
            if not selectable:
                current.active = False
                return None
            # The reference implementation uses np.argmax, so ties are
            # deterministic in insertion order.
            current = max(
                selectable,
                key=lambda child: (self._child_score(current, child), -child.node_id),
            )
        return None

    def _select_candidate(
        self, nodes: dict[int, MEEANode], root: MEEANode
    ) -> tuple[MEEANode | None, int]:
        openings: list[MEEANode] = []
        simulations_run = 0
        for _ in range(self.simulations):
            leaf = self._select_leaf(nodes, root)
            simulations_run += 1
            if leaf is not None:
                openings.append(leaf)
            if not root.active:
                break
        if not openings:
            return None, simulations_run
        return min(openings, key=lambda node: (node.f, node.node_id)), simulations_run

    @staticmethod
    def _propagate_activity(nodes: dict[int, MEEANode], start: MEEANode) -> None:
        current: MEEANode | None = start
        while current is not None:
            if current.expanded:
                current.active = any(nodes[node_id].active for node_id in current.children)
            if current.parent_id is None:
                break
            current = nodes[current.parent_id]

    def _backup_f(self, nodes: dict[int, MEEANode], node: MEEANode) -> None:
        value = node.f
        self.min_max.update(value)
        current: MEEANode | None = node
        while current is not None:
            current.f_backups.append(value)
            current = nodes[current.parent_id] if current.parent_id is not None else None

    @staticmethod
    def _action_record(
        action: dict,
        product: str,
        product_depth: int,
        precursors: list[str],
        stock: set[str],
        action_cost: float,
    ) -> dict:
        return {
            "product": product,
            "product_depth": product_depth,
            "precursors": precursors,
            "precursors_in_stock": [value for value in precursors if value in stock],
            "sources": action.get("sources", []),
            "candidate_rank": action.get("rank"),
            "reranker_score": action.get("reranker_score"),
            "policy_probability": action.get("policy_probability"),
            "policy_probability_mode": action.get("policy_probability_mode"),
            "policy_probability_components": action.get(
                "policy_probability_components", {}
            ),
            "action_cost": action_cost,
        }

    def search(self, target_smiles: str) -> dict:
        start_time = time.monotonic()
        target = canonical_molecule(target_smiles)
        if not target:
            raise ValueError(f"Invalid target SMILES: {target_smiles}")
        if target in self.stock:
            return self._target_in_stock_result(target, start_time)

        root_state = ((target, 0),)
        root = MEEANode(
            node_id=0,
            state=root_state,
            g=0.0,
            h=self._heuristic(root_state),
            reactions=0,
            parent_id=None,
            action=None,
            lineages={target: frozenset({target})},
        )
        self.min_max = MinMaxStats()
        self.min_max.update(root.f)
        nodes: dict[int, MEEANode] = {0: root}
        best_g = {root.state: 0.0}
        next_node_id = 1
        expanded = generated = 0
        expansion_requests = cache_misses = cache_hits = 0
        dead_ends = rejected_cycles = rejected_depth = 0
        lookahead_simulations = 0
        stale_states = 0
        best_partial = root
        termination = "frontier_exhausted"

        while root.active:
            if time.monotonic() - start_time >= self.time_limit_seconds:
                termination = "time_limit"
                break
            if expanded >= self.max_expansions:
                termination = "expansion_limit"
                break
            if expansion_requests >= self.max_expansion_requests:
                termination = "expansion_request_limit"
                break

            node, simulations_run = self._select_candidate(nodes, root)
            lookahead_simulations += simulations_run
            if node is None:
                termination = "frontier_exhausted"
                break
            if node.g > best_g.get(node.state, math.inf) + 1e-12:
                node.active = False
                stale_states += 1
                self._propagate_activity(nodes, node)
                continue

            product, product_depth = self._choose_product(node.state)
            expansion = self.expand_one(product)
            expanded += 1
            expansion_requests += 1
            if expansion.get("cache_hit"):
                cache_hits += 1
            else:
                cache_misses += 1

            node.expanded = True
            actions = expansion.get("actions", [])
            if not actions:
                node.active = False
                dead_ends += 1
                self._backup_f(nodes, node)
                self._propagate_activity(nodes, node)
                continue

            # Several one-step candidates can canonicalize to the same AND
            # state.  Keep only its cheapest edge before assigning priors.
            # Without this local transposition check a later, more expensive
            # duplicate could overwrite best_g and remain selectable.
            pending_by_state: dict[tuple[tuple[str, int], ...], tuple] = {}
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
                action_cost = self.step_penalty + float(
                    action.get("search_cost", 0.0)
                )
                child_g = node.g + action_cost
                if child_g >= best_g.get(child_state, math.inf) - 1e-12:
                    continue
                candidate = (
                    action,
                    precursors,
                    child_state,
                    child_lineages,
                    child_g,
                    action_cost,
                )
                incumbent = pending_by_state.get(child_state)
                if incumbent is None or child_g < incumbent[4] - 1e-12:
                    pending_by_state[child_state] = candidate

            pending = list(pending_by_state.values())

            if not pending:
                node.active = False
                dead_ends += 1
                self._backup_f(nodes, node)
                self._propagate_activity(nodes, node)
                continue

            uniform_prior = 1.0 / len(pending)
            solved_node: MEEANode | None = None
            for (
                action,
                precursors,
                child_state,
                child_lineages,
                child_g,
                action_cost,
            ) in pending:
                child = MEEANode(
                    node_id=next_node_id,
                    state=child_state,
                    g=child_g,
                    h=self._heuristic(child_state),
                    reactions=node.reactions + 1,
                    parent_id=node.node_id,
                    action=self._action_record(
                        action,
                        product,
                        product_depth,
                        precursors,
                        self.stock,
                        action_cost,
                    ),
                    lineages=child_lineages,
                    prior=uniform_prior,
                )
                nodes[next_node_id] = child
                node.children.append(next_node_id)
                best_g[child_state] = child_g
                next_node_id += 1
                generated += 1
                if (len(child.state), child.h, child.g) < (
                    len(best_partial.state),
                    best_partial.h,
                    best_partial.g,
                ):
                    best_partial = child
                if not child.state and solved_node is None:
                    solved_node = child

            self._backup_f(nodes, node)
            self._propagate_activity(nodes, node)
            if solved_node is not None:
                return self._result(
                    True,
                    "success",
                    target,
                    nodes,
                    solved_node,
                    expanded,
                    generated,
                    expansion_requests,
                    cache_misses,
                    cache_hits,
                    dead_ends,
                    rejected_cycles,
                    rejected_depth,
                    lookahead_simulations,
                    stale_states,
                    start_time,
                )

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
            lookahead_simulations,
            stale_states,
            start_time,
        )

    def _target_in_stock_result(self, target: str, start_time: float) -> dict:
        return {
            "success": True,
            "termination": "target_in_stock",
            "target": target,
            "route": [],
            "route_reactions": 0,
            "route_cost": 0.0,
            "remaining_unsolved": [],
            "metrics": {
                "expanded_states": 0,
                "expansion_requests": 0,
                "generated_states": 1,
                "model_calls": 0,
                "expander_cache_misses": 0,
                "cache_hits": 0,
                "dead_ends": 0,
                "rejected_cycles": 0,
                "rejected_depth": 0,
                "lookahead_simulations": 0,
                "stale_states": 0,
                "elapsed_seconds": time.monotonic() - start_time,
            },
            "search_config": self._search_config(),
        }

    def _search_config(self) -> dict:
        return {
            "algorithm": "MEEA*-style shared-heuristic",
            "priority": "look-ahead candidate selection over g + h",
            "simulations": self.simulations,
            "cpuct": self.cpuct,
            "step_penalty": self.step_penalty,
            "heuristic": self.heuristic_name,
            "max_expansions": self.max_expansions,
            "max_expansion_requests": self.max_expansion_requests,
            "max_depth": self.max_depth,
            "time_limit_seconds": self.time_limit_seconds,
            "path_consistency_value_model": False,
            "reproduction_claim": "controlled adaptation; not MEEA*-PC",
        }

    def _result(
        self,
        success: bool,
        termination: str,
        target: str,
        nodes: dict[int, MEEANode],
        final_node: MEEANode,
        expanded: int,
        generated: int,
        expansion_requests: int,
        cache_misses: int,
        cache_hits: int,
        dead_ends: int,
        rejected_cycles: int,
        rejected_depth: int,
        lookahead_simulations: int,
        stale_states: int,
        start_time: float,
    ) -> dict:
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
                "lookahead_simulations": lookahead_simulations,
                "stale_states": stale_states,
                "elapsed_seconds": time.monotonic() - start_time,
            },
            "search_config": self._search_config(),
        }

