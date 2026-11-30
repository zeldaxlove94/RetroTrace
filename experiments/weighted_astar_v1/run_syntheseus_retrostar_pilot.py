#!/usr/bin/env python3
"""Run a resumable development pilot over deterministic PaRoutes targets."""

from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import math
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from syntheseus import Molecule
from syntheseus.search.algorithms.best_first import retro_star
from syntheseus.search.algorithms.best_first.retro_star import RetroStarSearch
from syntheseus.search.analysis.route_extraction import iter_routes_time_order
from syntheseus.search.mol_inventory import SmilesListInventory
from syntheseus.search.node_evaluation.common import (
    ConstantNodeEvaluator,
    ReactionModelLogProbCost,
)

from run_syntheseus_retrostar_smoke import (
    graph_items,
    json_safe,
    read_counter,
    serialize_route,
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
        default="global_softmax",
    )
    parser.add_argument(
        "--ranking-mode",
        choices=("learned_reranker", "generator_score"),
        default="learned_reranker",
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
        default="PAROUTES_DEVELOPMENT_PILOT_ONLY",
    )
    parser.add_argument(
        "--cache-policy",
        default="development_shared_persistent_cache",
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
    route_lengths = [
        float(row["result"]["first_route"]["reaction_count"])
        for row in stock_connected
    ]
    route_costs = [
        float(row["result"]["first_route"]["total_policy_cost"])
        for row in stock_connected
    ]
    elapsed = [float(row["result"]["elapsed_seconds"]) for row in results]
    calls = [
        int(row["result"].get("syntheseus_model_calls") or 0)
        for row in results
    ]
    limit = int(run_config["model_call_limit"])
    return {
        "schema": "dgta-syntheseus-retrostar-pilot-summary-v1",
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
            "stock_connected_route": (
                len(stock_connected) / len(results) if results else 0.0
            ),
        },
        "means": {
            "elapsed_seconds": mean(elapsed),
            "route_reactions": mean(route_lengths),
            "route_policy_cost": mean(route_costs),
            "syntheseus_model_calls": mean([float(value) for value in calls]),
        },
        "totals": {
            "elapsed_seconds": sum(elapsed),
            "syntheseus_model_calls": sum(
                int(row["result"].get("syntheseus_model_calls") or 0)
                for row in results
            ),
            "request_limit_overshoot": sum(max(0, value - limit) for value in calls),
            "dgta_model_calls": sum(
                int(row["result"].get("dgta_model_calls") or 0)
                for row in results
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
                "reaction_count": (
                    (row["result"].get("first_route") or {}).get(
                        "reaction_count"
                    )
                ),
                "syntheseus_model_calls": int(
                    row["result"].get("syntheseus_model_calls") or 0
                ),
                "dgta_model_calls": int(
                    row["result"].get("dgta_model_calls") or 0
                ),
                "dgta_persistent_cache_hits": int(
                    row["result"].get("dgta_persistent_cache_hits") or 0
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
        ranking_mode=args.ranking_mode,
    )
    run_config = {
        "algorithm": "Syntheseus Retro*-0",
        "value_function": "constant_zero",
        "reaction_cost": "negative_log_policy_probability",
        "model_call_limit": args.model_call_limit,
        "time_limit_seconds": args.time_limit_seconds,
        "stop_condition": "first_stock_connected_solution_or_limit",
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
        "cache_policy": args.cache_policy,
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
        first_route = None
        route_error = None
        if bool(graph.root_node.has_solution):
            try:
                extracted = next(
                    itertools.islice(
                        iter_routes_time_order(graph, max_routes=1), 1
                    ),
                    None,
                )
                if extracted is not None:
                    first_route = serialize_route(extracted, canonical_stock)
            except Exception as exc:
                route_error = f"{type(exc).__name__}: {exc}"

        result = {
            "schema": "dgta-syntheseus-retrostar-pilot-target-v1",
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
                "syntheseus_model_calls": read_counter(
                    reaction_model, "num_calls", "model_calls"
                ),
                "dgta_model_calls": expander.model_calls - before_model_calls,
                "dgta_persistent_cache_hits": expander.cache_hits - before_cache_hits,
                "search_iterations": (
                    int(search_metadata)
                    if isinstance(search_metadata, (int, np.integer))
                    else None
                ),
                "search_metadata": json_safe(search_metadata),
                "first_route": first_route,
                "route_export_error": route_error,
            },
        }
        atomic_json(output_path, result)
        completed.append(result)
        summary = summarize(completed, run_config)
        atomic_json(args.output_dir / "summary.json", summary)
        print(
            f"completed={position}/{len(target_rows)} target={target_id} "
            f"success={result['result']['success']} elapsed={elapsed:.1f}s",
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
