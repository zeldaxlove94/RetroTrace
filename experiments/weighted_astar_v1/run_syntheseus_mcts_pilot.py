#!/usr/bin/env python3
"""Run a resumable Syntheseus MolSet MCTS pilot on PaRoutes targets.

The defaults follow the public Syntheseus PaRoutes tutorial: binary solution
reward, constant 0.5 leaf value, reaction-model probability policy with
temperature 3, PUCB, and bound constant 100.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any, Collection

import numpy as np
import torch
from syntheseus import Molecule, SingleProductReaction
from syntheseus.search.algorithms.mcts.base import pucb_bound
from syntheseus.search.algorithms.mcts.molset import MolSetMCTS
from syntheseus.search.analysis.route_extraction import iter_routes_time_order
from syntheseus.search.mol_inventory import SmilesListInventory
from syntheseus.search.node_evaluation.common import (
    ConstantNodeEvaluator,
    HasSolutionValueFunction,
    ReactionModelProbPolicy,
)

from run_syntheseus_retrostar_smoke import (
    graph_items,
    json_safe,
    read_counter,
    serialize_reaction,
    sha256_file,
)
from single_step_expander import SingleStepExpander, canonical_molecule
from syntheseus_adapter import DGTABackwardReactionModel


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def stable_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def syntheseus_version() -> str:
    try:
        return importlib.metadata.version("syntheseus")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _route_nodes(route_result: Any) -> tuple[list[Any], Any]:
    extraction_metadata = None
    route = route_result
    if isinstance(route_result, tuple):
        if not route_result:
            raise ValueError("Route extractor returned an empty tuple")
        route = route_result[0]
        extraction_metadata = json_safe(route_result[1:])
    if isinstance(route, (set, frozenset, list, tuple)):
        return list(route), extraction_metadata
    return graph_items(route, "nodes"), extraction_metadata


def serialize_molset_route(
    graph: Any,
    route_result: Any,
    canonical_stock: set[str],
) -> dict[str, Any]:
    """Serialize a MolSet route whose reactions live on graph edges."""

    nodes, extraction_metadata = _route_nodes(route_result)
    selected: Collection[Any] = set(nodes)
    edge_rows: list[tuple[int, float, SingleProductReaction]] = []
    graph_backend = getattr(graph, "_graph", None)
    if graph_backend is None:
        raise TypeError("MolSet graph has no _graph backend")
    for parent in nodes:
        for child in graph.successors(parent):
            if child not in selected:
                continue
            reaction = graph_backend.edges[parent, child].get("reaction")
            if isinstance(reaction, SingleProductReaction):
                depth = int(getattr(parent, "depth", 0))
                created = getattr(child, "creation_time", None)
                created_key = created.timestamp() if created is not None else 0.0
                edge_rows.append((depth, created_key, reaction))
    edge_rows.sort(key=lambda item: (item[0], item[1], str(item[2])))
    reactions = [serialize_reaction(item[2]) for item in edge_rows]
    products = {reaction["product"] for reaction in reactions}
    reactants = {
        reactant
        for reaction in reactions
        for reactant in reaction["reactants"]
    }
    terminal_molecules = sorted(reactants - products)
    terminal_stock_membership = {
        smiles: canonical_molecule(smiles) in canonical_stock
        for smiles in terminal_molecules
    }
    total_policy_cost = sum(
        -math.log(max(float(reaction["metadata"].get("probability", 0.0)), 1e-12))
        for reaction in reactions
    )
    node_types: dict[str, int] = {}
    for node in nodes:
        name = type(node).__name__
        node_types[name] = node_types.get(name, 0) + 1
    return {
        "route_object_type": type(route_result).__name__,
        "extraction_metadata": extraction_metadata,
        "node_types": node_types,
        "reaction_count": len(reactions),
        "total_policy_cost": total_policy_cost,
        "reactions": reactions,
        "terminal_molecules": terminal_molecules,
        "terminal_stock_membership": terminal_stock_membership,
        "all_terminal_molecules_in_stock": bool(terminal_molecules)
        and all(terminal_stock_membership.values()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--stock", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-targets", type=int, default=10)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--model-call-limit", type=int, default=100)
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
        default="branch_balanced",
    )
    parser.add_argument(
        "--ranking-mode",
        choices=("learned_reranker", "generator_score"),
        default="generator_score",
    )
    parser.add_argument("--policy-temperature", type=float, default=3.0)
    parser.add_argument("--value-constant", type=float, default=0.5)
    parser.add_argument("--bound-constant", type=float, default=100.0)
    parser.add_argument(
        "--stop-on-first-solution",
        action="store_true",
        help="Stop as soon as the root becomes stock-connected.",
    )
    parser.add_argument(
        "--target-id",
        action="append",
        default=[],
        help="Optionally select one or more target IDs from --targets.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--claim-policy",
        default="PAROUTES_DEVELOPMENT_MCTS_PILOT_ONLY",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def summarize(results: list[dict[str, Any]], run_config: dict[str, Any]) -> dict[str, Any]:
    successful = [row for row in results if row["result"]["success"]]
    stock_connected = [
        row
        for row in successful
        if (row["result"].get("first_route") or {}).get(
            "all_terminal_molecules_in_stock", False
        )
    ]
    elapsed = [float(row["result"]["elapsed_seconds"]) for row in results]
    route_lengths = [
        float(row["result"]["first_route"]["reaction_count"])
        for row in stock_connected
    ]
    route_costs = [
        float(row["result"]["first_route"]["total_policy_cost"])
        for row in stock_connected
    ]
    calls = [
        int(row["result"].get("syntheseus_model_calls") or 0)
        for row in results
    ]
    limit = int(run_config["model_call_limit"])
    return {
        "schema": "dgta-syntheseus-mcts-pilot-summary-v1",
        "claim_policy": run_config["claim_policy"],
        "run_config": run_config,
        "counts": {
            "completed": len(results),
            "search_success": len(successful),
            "stock_connected_route": len(stock_connected),
            "targets_over_request_limit": sum(value > limit for value in calls),
        },
        "rates": {
            "search_success": len(successful) / len(results) if results else 0.0,
            "stock_connected_route": len(stock_connected) / len(results) if results else 0.0,
        },
        "means": {
            "elapsed_seconds": mean(elapsed),
            "route_reactions": mean(route_lengths),
            "route_policy_cost": mean(route_costs),
            "syntheseus_model_calls": mean([float(value) for value in calls]),
        },
        "totals": {
            "elapsed_seconds": sum(elapsed),
            "syntheseus_model_calls": sum(calls),
            "request_limit_overshoot": sum(max(0, value - limit) for value in calls),
            "dgta_model_calls": sum(
                int(row["result"].get("dgta_model_calls") or 0) for row in results
            ),
            "dgta_persistent_cache_hits": sum(
                int(row["result"].get("dgta_persistent_cache_hits") or 0)
                for row in results
            ),
        },
        "targets": [
            {
                "target_id": row["target"]["target_id"],
                "success": row["result"]["success"],
                "stock_connected": bool(
                    (row["result"].get("first_route") or {}).get(
                        "all_terminal_molecules_in_stock", False
                    )
                ),
                "elapsed_seconds": row["result"]["elapsed_seconds"],
                "syntheseus_model_calls": row["result"].get(
                    "syntheseus_model_calls"
                ),
                "request_limit_overshoot": row["result"].get(
                    "request_limit_overshoot"
                ),
                "reaction_count": (row["result"].get("first_route") or {}).get(
                    "reaction_count"
                ),
            }
            for row in results
        ],
    }


def main() -> None:
    args = parse_args()
    if args.max_targets <= 0:
        raise ValueError("--max-targets must be positive")
    if args.num_shards <= 0:
        raise ValueError("--num-shards must be positive")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("--shard-index must be in [0, --num-shards)")
    if args.model_call_limit <= 0:
        raise ValueError("--model-call-limit must be positive")
    if args.time_limit_seconds <= 0:
        raise ValueError("--time-limit-seconds must be positive")
    if args.policy_temperature <= 0:
        raise ValueError("--policy-temperature must be positive")
    if not 0.0 <= args.value_constant <= 1.0:
        raise ValueError("--value-constant must be in [0, 1]")
    if args.bound_constant < 0:
        raise ValueError("--bound-constant must be non-negative")

    all_target_rows = [
        json.loads(line)
        for line in args.targets.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.target_id:
        if args.num_shards != 1 or args.shard_index != 0:
            raise ValueError("--target-id cannot be combined with sharding")
        requested = set(args.target_id)
        target_rows = [
            row for row in all_target_rows if str(row.get("target_id")) in requested
        ]
        found = {str(row.get("target_id")) for row in target_rows}
        missing = sorted(requested - found)
        if missing:
            raise ValueError(f"Requested target IDs not found: {missing}")
    else:
        target_rows = [
            row
            for position, row in enumerate(all_target_rows)
            if position % args.num_shards == args.shard_index
        ][: args.max_targets]
    if not target_rows:
        raise RuntimeError("No target records selected")

    stock_lines = [
        line.strip()
        for line in args.stock.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    canonical_stock = {
        value for smiles in stock_lines if (value := canonical_molecule(smiles))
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
        ranking_mode=args.ranking_mode,
    )
    run_config = {
        "algorithm": "Syntheseus MolSetMCTS",
        "reward_function": "has_solution_binary",
        "value_function": "constant",
        "value_constant": args.value_constant,
        "policy": "reaction_model_probability",
        "policy_temperature": args.policy_temperature,
        "bound_function": "pucb",
        "bound_constant": args.bound_constant,
        "model_call_limit": args.model_call_limit,
        "request_limit_semantics": (
            "Syntheseus reaction-model cache misses (unique molecule requests); "
            "MolSet batches may overshoot the nominal limit on the final iteration"
        ),
        "time_limit_seconds": args.time_limit_seconds,
        "stop_on_first_solution": args.stop_on_first_solution,
        "seed": args.seed,
        "branch_mode": args.branch_mode,
        "probability_mode": args.probability_mode,
        "ranking_mode": args.ranking_mode,
        "selected_target_ids": [str(row["target_id"]) for row in target_rows],
        "max_targets": len(target_rows),
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "targets_sha256": sha256_file(args.targets),
        "stock_sha256": sha256_file(args.stock),
        "manifest_fingerprint": expander.manifest["fingerprint"],
        "cache_namespace": expander.namespace,
        "runner_sha256": sha256_file(Path(__file__)),
        "syntheseus_version": syntheseus_version(),
        "reference_configuration": (
            "Syntheseus PaRoutes tutorial v0.7.2; API verified against v0.8.0"
        ),
        "cache_policy": "development_shared_persistent_expansion_cache",
        "claim_policy": args.claim_policy,
    }
    run_fingerprint = stable_hash(run_config)
    run_config["run_fingerprint"] = run_fingerprint
    args.output_dir.mkdir(parents=True, exist_ok=True)

    completed: list[dict[str, Any]] = []
    for position, target_row in enumerate(target_rows, start=1):
        target_id = str(target_row["target_id"])
        output_path = args.output_dir / "targets" / f"{target_id}.json"
        if output_path.exists() and not args.overwrite:
            existing = json.loads(output_path.read_text(encoding="utf-8"))
            if existing.get("run_fingerprint") != run_fingerprint:
                raise RuntimeError(
                    f"Existing result has different run configuration: {output_path}"
                )
            completed.append(existing)
            print(f"resumed={position}/{len(target_rows)} target={target_id}", flush=True)
            continue

        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        target = canonical_molecule(target_row["product_smiles"])
        if not target:
            raise ValueError(f"Invalid target SMILES: {target_id}")
        before_model_calls = expander.model_calls
        before_cache_hits = expander.cache_hits
        reaction_model = DGTABackwardReactionModel(expander=expander, use_cache=True)
        search = MolSetMCTS(
            reaction_model=reaction_model,
            mol_inventory=inventory,
            reward_function=HasSolutionValueFunction(),
            value_function=ConstantNodeEvaluator(args.value_constant),
            policy=ReactionModelProbPolicy(
                normalize=True,
                temperature=args.policy_temperature,
            ),
            bound_function=pucb_bound,
            bound_constant=args.bound_constant,
            limit_reaction_model_calls=args.model_call_limit,
            time_limit_s=args.time_limit_seconds,
            stop_on_first_solution=args.stop_on_first_solution,
            random_state=random.Random(args.seed),
        )
        started = time.perf_counter()
        graph, search_metadata = search.run_from_mol(Molecule(target))
        elapsed = time.perf_counter() - started
        nodes = graph_items(graph, "nodes")
        edges = graph_items(graph, "edges")
        first_route = None
        route_error = None
        if bool(graph.root_node.has_solution):
            try:
                extracted = next(
                    itertools.islice(iter_routes_time_order(graph, max_routes=1), 1),
                    None,
                )
                if extracted is not None:
                    first_route = serialize_molset_route(
                        graph, extracted, canonical_stock
                    )
            except Exception as exc:
                route_error = f"{type(exc).__name__}: {exc}"

        syntheseus_calls = read_counter(reaction_model, "num_calls", "model_calls")
        result = {
            "schema": "dgta-syntheseus-mcts-pilot-target-v1",
            "claim_policy": args.claim_policy,
            "run_fingerprint": run_fingerprint,
            "target": {
                "target_id": target_id,
                "product_smiles": target,
                "source_index": target_row.get("source_index"),
                "pilot_position": position,
            },
            "result": {
                "success": bool(graph.root_node.has_solution),
                "elapsed_seconds": elapsed,
                "graph_nodes": len(nodes),
                "graph_edges": len(edges),
                "syntheseus_model_calls": syntheseus_calls,
                "request_limit_overshoot": max(
                    0, int(syntheseus_calls or 0) - args.model_call_limit
                ),
                "dgta_model_calls": expander.model_calls - before_model_calls,
                "dgta_persistent_cache_hits": expander.cache_hits - before_cache_hits,
                "search_iterations": (
                    int(search_metadata)
                    if isinstance(search_metadata, (int, np.integer))
                    else None
                ),
                "search_metadata": json_safe(search_metadata),
                "root_visits": int(getattr(graph.root_node, "num_visit", 0)),
                "root_mcts_value": json_safe(
                    getattr(graph.root_node, "data", {}).get("mcts_value")
                ),
                "first_route": first_route,
                "route_export_error": route_error,
            },
        }
        atomic_json(output_path, result)
        completed.append(result)
        atomic_json(args.output_dir / "summary.json", summarize(completed, run_config))
        print(
            f"completed={position}/{len(target_rows)} target={target_id} "
            f"success={result['result']['success']} calls={syntheseus_calls} "
            f"elapsed={elapsed:.1f}s",
            flush=True,
        )
        del graph, search, reaction_model
        gc.collect()
        torch.cuda.empty_cache()

    summary = summarize(completed, run_config)
    atomic_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
