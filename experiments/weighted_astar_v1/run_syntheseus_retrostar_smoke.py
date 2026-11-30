#!/usr/bin/env python3
"""Run one development-only PaRoutes target with Syntheseus Retro*-0."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from syntheseus import Molecule, SingleProductReaction
from syntheseus.search.algorithms.best_first import retro_star
from syntheseus.search.algorithms.best_first.retro_star import RetroStarSearch
from syntheseus.search.analysis.route_extraction import iter_routes_time_order
from syntheseus.search.mol_inventory import SmilesListInventory
from syntheseus.search.node_evaluation.common import (
    ConstantNodeEvaluator,
    ReactionModelLogProbCost,
)

from single_step_expander import SingleStepExpander, canonical_molecule
from syntheseus_adapter import DGTABackwardReactionModel


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    return str(value)


def graph_items(graph: Any, name: str) -> list[Any]:
    value = getattr(graph, name, None)
    if value is None:
        for container_name in ("_graph", "graph"):
            container = getattr(graph, container_name, None)
            candidate = getattr(container, name, None)
            if candidate is not None:
                value = candidate
                break
    if value is None:
        return []
    return list(value() if callable(value) else value)


def read_counter(instance: Any, *names: str) -> int | None:
    for name in names:
        value = getattr(instance, name, None)
        if value is None:
            continue
        try:
            value = value() if callable(value) else value
            return int(value)
        except (TypeError, ValueError):
            continue
    return None


def serialize_reaction(reaction: SingleProductReaction) -> dict[str, Any]:
    return {
        "product": reaction.product.smiles,
        "reactants": sorted(molecule.smiles for molecule in reaction.reactants),
        "metadata": json_safe(reaction.metadata),
    }


def serialize_route(route_result: Any, canonical_stock: set[str]) -> dict[str, Any]:
    extraction_metadata = None
    route = route_result
    if isinstance(route_result, tuple):
        if not route_result:
            raise ValueError("Route extractor returned an empty tuple")
        route = route_result[0]
        extraction_metadata = json_safe(route_result[1:])
    reactions: list[dict[str, Any]] = []
    molecules: set[str] = set()
    node_types: dict[str, int] = {}
    if isinstance(route, (set, frozenset, list)):
        route_nodes = list(route)
    else:
        route_nodes = graph_items(route, "nodes")
    for node in route_nodes:
        node_type = type(node).__name__
        node_types[node_type] = node_types.get(node_type, 0) + 1
        candidate = getattr(node, "reaction", node)
        if isinstance(candidate, SingleProductReaction):
            reactions.append(serialize_reaction(candidate))
            molecules.add(candidate.product.smiles)
            molecules.update(molecule.smiles for molecule in candidate.reactants)
        else:
            molecule = getattr(node, "mol", None)
            if molecule is not None and hasattr(molecule, "smiles"):
                molecules.add(molecule.smiles)
    products = {reaction["product"] for reaction in reactions}
    reactants = {
        reactant
        for reaction in reactions
        for reactant in reaction["reactants"]
    }
    terminal_molecules = sorted(reactants - products)
    terminal_stock_membership = {
        smiles: smiles in canonical_stock for smiles in terminal_molecules
    }
    total_policy_cost = sum(
        -math.log(max(float(reaction["metadata"].get("probability", 0.0)), 1e-12))
        for reaction in reactions
    )
    return {
        "route_object_type": type(route).__name__,
        "extraction_metadata": extraction_metadata,
        "node_types": node_types,
        "reaction_count": len(reactions),
        "total_policy_cost": total_policy_cost,
        "molecule_count": len(molecules),
        "reactions": reactions,
        "terminal_molecules": terminal_molecules,
        "terminal_stock_membership": terminal_stock_membership,
        "all_terminal_molecules_in_stock": bool(terminal_molecules)
        and all(terminal_stock_membership.values()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-file", type=Path, required=True)
    parser.add_argument("--stock", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model-call-limit", type=int, default=25)
    parser.add_argument("--time-limit-seconds", type=float, default=300.0)
    parser.add_argument("--atom-threshold", type=float, default=0.85)
    parser.add_argument("--candidates-per-branch", type=int, default=5)
    parser.add_argument("--num-beams", type=int, default=5)
    parser.add_argument("--max-input-length", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--branch-mode", choices=("dual", "product", "edit"), default="dual"
    )
    parser.add_argument(
        "--probability-mode",
        choices=("global_softmax", "branch_balanced", "branch_conditional_max"),
        default="global_softmax",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.model_call_limit <= 0:
        raise ValueError("--model-call-limit must be positive")
    if args.time_limit_seconds <= 0:
        raise ValueError("--time-limit-seconds must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    target_row = json.loads(args.target_file.read_text(encoding="utf-8"))
    target = canonical_molecule(target_row["product_smiles"])
    if not target:
        raise ValueError("Invalid product_smiles in --target-file")

    stock_lines = [
        line.strip()
        for line in args.stock.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    canonical_stock = {
        value
        for smiles in stock_lines
        if (value := canonical_molecule(smiles))
    }
    inventory = SmilesListInventory(stock_lines, canonicalize=True)
    expander = SingleStepExpander(
        manifest_path=args.manifest,
        cache_dir=args.cache_dir,
        device=args.device,
        atom_threshold=args.atom_threshold,
        candidates_per_branch=args.candidates_per_branch,
        num_beams=args.num_beams,
        max_input_length=args.max_input_length,
        max_new_tokens=args.max_new_tokens,
        branch_mode=args.branch_mode,
        probability_mode=args.probability_mode,
    )
    reaction_model = DGTABackwardReactionModel(
        expander=expander,
        use_cache=True,
    )
    search = RetroStarSearch(
        reaction_model=reaction_model,
        mol_inventory=inventory,
        or_node_cost_fn=retro_star.MolIsPurchasableCost(),
        and_node_cost_fn=ReactionModelLogProbCost(normalize=False),
        value_function=ConstantNodeEvaluator(0.0),
        limit_reaction_model_calls=args.model_call_limit,
        time_limit_s=args.time_limit_seconds,
    )

    started = time.perf_counter()
    graph, search_metadata = search.run_from_mol(Molecule(target))
    elapsed = time.perf_counter() - started
    nodes = graph_items(graph, "nodes")
    edges = graph_items(graph, "edges")
    node_types: dict[str, int] = {}
    for node in nodes:
        name = type(node).__name__
        node_types[name] = node_types.get(name, 0) + 1

    routes = []
    route_error = None
    if bool(graph.root_node.has_solution):
        try:
            first_route = next(
                itertools.islice(iter_routes_time_order(graph, max_routes=1), 1), None
            )
            if first_route is not None:
                routes.append(serialize_route(first_route, canonical_stock))
        except Exception as exc:  # Preserve a successful search if route export changes.
            route_error = f"{type(exc).__name__}: {exc}"

    result = {
        "schema": "dgta-syntheseus-retrostar-smoke-v5",
        "claim_policy": "PAROUTES_DEVELOPMENT_SMOKE_ONLY",
        "target": {
            "target_id": target_row.get("target_id"),
            "product_smiles": target,
            "source_index": target_row.get("source_index"),
            "target_file": str(args.target_file),
            "target_file_sha256": sha256_file(args.target_file),
        },
        "stock": {
            "path": str(args.stock),
            "sha256": sha256_file(args.stock),
            "raw_nonempty_records": len(stock_lines),
            "unique_canonical_records": len(canonical_stock),
        },
        "model": {
            "manifest": str(args.manifest),
            "manifest_file_sha256": sha256_file(args.manifest),
            "manifest_fingerprint": expander.manifest["fingerprint"],
            "cache_namespace": expander.namespace,
        },
        "search": {
            "algorithm": "Syntheseus Retro*-0",
            "value_function": "constant_zero",
            "reaction_cost": "negative_log_policy_probability",
            "model_call_limit": args.model_call_limit,
            "time_limit_seconds": args.time_limit_seconds,
            "seed": args.seed,
            "syntheseus_reaction_cache": True,
            "branch_mode": args.branch_mode,
            "probability_mode": args.probability_mode,
        },
        "result": {
            "success": bool(graph.root_node.has_solution),
            "elapsed_seconds": elapsed,
            "graph_nodes": len(nodes),
            "graph_edges": len(edges),
            "node_types": node_types,
            "syntheseus_model_calls": read_counter(
                reaction_model, "num_calls", "model_calls"
            ),
            "syntheseus_cache_hits": read_counter(
                reaction_model, "num_cache_hits", "cache_hits"
            ),
            "dgta_model_calls": reaction_model.dgta_model_calls,
            "dgta_persistent_cache_hits": reaction_model.dgta_cache_hits,
            "search_iterations": (
                int(search_metadata)
                if isinstance(search_metadata, (int, np.integer))
                else None
            ),
            "search_metadata": json_safe(search_metadata),
            "first_route": routes[0] if routes else None,
            "route_export_error": route_error,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
