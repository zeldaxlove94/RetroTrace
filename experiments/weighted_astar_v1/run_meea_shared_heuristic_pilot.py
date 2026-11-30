#!/usr/bin/env python3
"""Run a resumable development pilot for MEEA*-style shared-heuristic search."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from meea_shared_heuristic import MEEASharedHeuristic, load_stock
from single_step_expander import SingleStepExpander, canonical_molecule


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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    parser.add_argument(
        "--claim-policy",
        default="PAROUTES_DEVELOPMENT_PILOT_ONLY",
        choices=(
            "PAROUTES_DEVELOPMENT_PILOT_ONLY",
            "POST_HOC_PAIRED_MEEA_BASELINE_ON_FIXED_CONFIRMATORY500",
        ),
    )
    parser.add_argument(
        "--cache-policy",
        default="development_shared_persistent_cache",
        choices=(
            "development_shared_persistent_cache",
            "confirmatory_per_shard_persistent_cache",
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-targets", type=int, default=10)
    parser.add_argument("--target-id", action="append", default=[])
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--stop-after", type=int, default=0)
    parser.add_argument("--simulations", type=int, default=100)
    parser.add_argument("--cpuct", type=float, default=4.0)
    parser.add_argument("--heuristic", choices=("zero", "complexity"), default="complexity")
    parser.add_argument("--step-penalty", type=float, default=0.0)
    parser.add_argument("--max-expansions", type=int, default=100)
    parser.add_argument("--max-expansion-requests", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=0)
    parser.add_argument("--time-limit-seconds", type=float, default=300.0)
    parser.add_argument("--atom-threshold", type=float, default=0.85)
    parser.add_argument("--candidates-per-branch", type=int, default=5)
    parser.add_argument("--num-beams", type=int, default=5)
    parser.add_argument("--max-input-length", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def summarize(results: list[dict[str, Any]], run_config: dict[str, Any]) -> dict:
    successes = [row for row in results if row["result"]["success"]]
    elapsed = [float(row["result"]["metrics"]["elapsed_seconds"]) for row in results]
    lengths = [float(row["result"]["route_reactions"]) for row in successes]
    requests = [
        float(row["result"]["metrics"]["expansion_requests"]) for row in results
    ]
    simulations = [
        float(row["result"]["metrics"]["lookahead_simulations"]) for row in results
    ]
    terminations = Counter(str(row["result"]["termination"]) for row in results)
    return {
        "schema": "dgta-meea-shared-heuristic-pilot-summary-v1",
        "claim_policy": run_config["claim_policy"],
        "run_config": run_config,
        "counts": {
            "completed": len(results),
            "stock_connected_route": len(successes),
        },
        "rates": {
            "stock_connected_route": len(successes) / len(results) if results else 0.0,
        },
        "means": {
            "elapsed_seconds": mean(elapsed),
            "route_reactions": mean(lengths),
            "expansion_requests": mean(requests),
            "lookahead_simulations": mean(simulations),
        },
        "totals": {
            "elapsed_seconds": sum(elapsed),
            "expansion_requests": sum(
                int(row["result"]["metrics"]["expansion_requests"])
                for row in results
            ),
            "expander_cache_misses": sum(
                int(row["result"]["metrics"]["expander_cache_misses"])
                for row in results
            ),
            "persistent_cache_hits": sum(
                int(row["result"]["metrics"]["cache_hits"]) for row in results
            ),
            "lookahead_simulations": sum(
                int(row["result"]["metrics"]["lookahead_simulations"])
                for row in results
            ),
        },
        "terminations": dict(sorted(terminations.items())),
        "targets": [
            {
                "target_id": row["target"]["target_id"],
                "success": bool(row["result"]["success"]),
                "stock_connected": bool(row["result"]["success"]),
                "termination": row["result"]["termination"],
                "elapsed_seconds": row["result"]["metrics"]["elapsed_seconds"],
                "expansion_requests": row["result"]["metrics"]["expansion_requests"],
                "lookahead_simulations": row["result"]["metrics"][
                    "lookahead_simulations"
                ],
                "reaction_count": (
                    row["result"]["route_reactions"]
                    if row["result"]["success"]
                    else None
                ),
            }
            for row in results
        ],
    }


def main() -> None:
    args = parse_args()
    if args.max_targets <= 0 or args.num_shards <= 0:
        raise ValueError("target and shard counts must be positive")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("--shard-index must be in [0, --num-shards)")
    if args.stop_after < 0 or args.max_depth < 0:
        raise ValueError("--stop-after and --max-depth must be non-negative")

    all_targets = [
        json.loads(line)
        for line in args.targets.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.target_id:
        requested = set(args.target_id)
        target_rows = [
            row for row in all_targets if str(row.get("target_id")) in requested
        ]
        missing = requested - {str(row.get("target_id")) for row in target_rows}
        if missing:
            raise ValueError(f"Requested target IDs not found: {sorted(missing)}")
    else:
        universe = all_targets[: args.max_targets]
        target_rows = [
            row
            for position, row in enumerate(universe)
            if position % args.num_shards == args.shard_index
        ]
    if not target_rows:
        raise RuntimeError("No target records selected")

    stock, stock_audit = load_stock(args.stock)
    expander = SingleStepExpander(
        manifest_path=args.manifest,
        cache_dir=args.cache_dir,
        device=args.device,
        atom_threshold=args.atom_threshold,
        candidates_per_branch=args.candidates_per_branch,
        num_beams=args.num_beams,
        max_input_length=args.max_input_length,
        max_new_tokens=args.max_new_tokens,
        branch_mode="dual",
        probability_mode="branch_balanced",
        ranking_mode="generator_score",
    )
    run_config = {
        "claim_policy": args.claim_policy,
        "algorithm": "MEEA*-style shared-heuristic",
        "reproduction_claim": "controlled adaptation; not MEEA*-PC",
        "priority": "K MCTS-lookahead simulations, then minimum g+h opening",
        "simulations": args.simulations,
        "cpuct": args.cpuct,
        "heuristic": args.heuristic,
        "heuristic_definition": (
            "sum(heavy_atoms/12 + 0.35*rings + 0.15*stereo) over unsolved molecules"
            if args.heuristic == "complexity"
            else "constant_zero"
        ),
        "path_consistency_value_model": False,
        "reaction_cost": "negative_log_policy_probability",
        "step_penalty": args.step_penalty,
        "max_expansions": args.max_expansions,
        "max_expansion_requests": args.max_expansion_requests,
        "max_depth": args.max_depth or None,
        "time_limit_seconds": args.time_limit_seconds,
        "seed": args.seed,
        "branch_mode": "dual",
        "probability_mode": "branch_balanced",
        "ranking_mode": "generator_score",
        "candidates_per_branch": args.candidates_per_branch,
        "num_beams": args.num_beams,
        "selected_target_ids": [str(row["target_id"]) for row in target_rows],
        "max_targets": len(target_rows),
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "targets_sha256": sha256_file(args.targets),
        "stock_sha256": sha256_file(args.stock),
        "stock_unique_canonical": stock_audit["unique_canonical"],
        "manifest_fingerprint": expander.manifest["fingerprint"],
        "cache_namespace": expander.namespace,
        "runner_sha256": sha256_file(Path(__file__)),
        "search_core_sha256": sha256_file(
            Path(__file__).with_name("meea_shared_heuristic.py")
        ),
        "budget_definition": "Every expander request counts, including persistent-cache hits.",
        "cache_policy": args.cache_policy,
    }
    run_config["run_fingerprint"] = stable_hash(run_config)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    completed: list[dict[str, Any]] = []
    processed = 0
    for position, target_row in enumerate(target_rows, start=1):
        target_id = str(target_row["target_id"])
        output_path = args.output_dir / "targets" / f"{target_id}.json"
        if output_path.exists() and not args.overwrite:
            existing = json.loads(output_path.read_text(encoding="utf-8"))
            if existing.get("run_fingerprint") != run_config["run_fingerprint"]:
                raise RuntimeError(f"Existing result has another config: {output_path}")
            completed.append(existing)
            print(f"resumed={position}/{len(target_rows)} target={target_id}", flush=True)
            continue
        if args.stop_after and processed >= args.stop_after:
            print(f"stopped_after={processed}; rerun to resume", flush=True)
            break

        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        target = canonical_molecule(target_row["product_smiles"])
        if not target:
            raise ValueError(f"Invalid target SMILES: {target_id}")
        searcher = MEEASharedHeuristic(
            expand=expander.expand,
            stock=stock,
            simulations=args.simulations,
            cpuct=args.cpuct,
            step_penalty=args.step_penalty,
            max_expansions=args.max_expansions,
            max_expansion_requests=args.max_expansion_requests,
            max_depth=args.max_depth or None,
            time_limit_seconds=args.time_limit_seconds,
            heuristic=args.heuristic,
        )
        result = searcher.search(target)
        record = {
            "schema": "dgta-meea-shared-heuristic-pilot-target-v1",
            "claim_policy": args.claim_policy,
            "run_fingerprint": run_config["run_fingerprint"],
            "target": {
                "target_id": target_id,
                "product_smiles": target,
                "source_index": target_row.get("source_index"),
                "pilot_position": position,
            },
            "result": result,
        }
        atomic_json(output_path, record)
        completed.append(record)
        processed += 1
        atomic_json(args.output_dir / "summary.json", summarize(completed, run_config))
        print(
            f"completed={position}/{len(target_rows)} target={target_id} "
            f"success={result['success']} termination={result['termination']} "
            f"requests={result['metrics']['expansion_requests']} "
            f"elapsed={result['metrics']['elapsed_seconds']:.1f}s",
            flush=True,
        )
        del searcher
        gc.collect()
        torch.cuda.empty_cache()

    summary = summarize(completed, run_config)
    atomic_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
