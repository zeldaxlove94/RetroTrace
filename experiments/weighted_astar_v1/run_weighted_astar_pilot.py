#!/usr/bin/env python3
"""Run a resumable development pilot for the AND-state Weighted A* search."""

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

from single_step_expander import SingleStepExpander, canonical_molecule
from weighted_astar import WeightedAStar, load_stock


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
    parser.add_argument("--lock-manifest", type=Path)
    parser.add_argument(
        "--claim-policy",
        default="PAROUTES_DEVELOPMENT_PILOT_ONLY",
        choices=(
            "PAROUTES_DEVELOPMENT_PILOT_ONLY",
            "LOCKED_PAROUTES_N5_EVALUATION",
            "POST_HOC_PAROUTES_CONFIRMATORY_EVALUATION",
            "STANDARD_PAROUTES_N5_FINAL_EVALUATION",
            "PHASE34_CHEMBL1000_ENGINEERING_SMOKE_ONLY",
            "PHASE34_CHEMBL1000_LOCKED_PILOT_ONLY",
            "STANDARD_CHEMBL1000_FROZEN_GENERALIZATION_EVALUATION",
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-targets", type=int, default=10)
    parser.add_argument("--target-id", action="append", default=[])
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument(
        "--stop-after",
        type=int,
        default=0,
        help="Operational limit for this invocation; excluded from the run fingerprint.",
    )
    parser.add_argument("--weight", type=float, default=1.5)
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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def summarize(results: list[dict[str, Any]], run_config: dict[str, Any]) -> dict[str, Any]:
    successes = [row for row in results if row["result"]["success"]]
    elapsed = [float(row["result"]["metrics"]["elapsed_seconds"]) for row in results]
    route_lengths = [float(row["result"]["route_reactions"]) for row in successes]
    requests = [
        float(row["result"]["metrics"]["expansion_requests"]) for row in results
    ]
    terminations = Counter(str(row["result"]["termination"]) for row in results)
    return {
        "schema": "dgta-weighted-astar-pilot-summary-v1",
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
            "route_reactions": mean(route_lengths),
            "expansion_requests": mean(requests),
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
                int(row["result"]["metrics"]["cache_hits"])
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
                "expansion_requests": row["result"]["metrics"][
                    "expansion_requests"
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
    if args.max_targets <= 0:
        raise ValueError("--max-targets must be positive")
    if args.num_shards <= 0:
        raise ValueError("--num-shards must be positive")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("--shard-index must be in [0, --num-shards)")
    if args.stop_after < 0:
        raise ValueError("--stop-after must be non-negative")
    if args.max_depth < 0:
        raise ValueError("--max-depth must be non-negative")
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
        found = {str(row.get("target_id")) for row in target_rows}
        missing = sorted(requested - found)
        if missing:
            raise ValueError(f"Requested target IDs not found: {missing}")
    else:
        target_universe = all_targets[: args.max_targets]
        target_rows = [
            row
            for position, row in enumerate(target_universe)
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
        branch_mode=args.branch_mode,
        probability_mode=args.probability_mode,
        ranking_mode=args.ranking_mode,
    )
    lock_manifest_sha256 = None
    if args.lock_manifest is not None:
        lock = json.loads(args.lock_manifest.read_text(encoding="utf-8"))
        if lock.get("schema") != "dgta-paroutes-locked-search-eval-v1":
            raise ValueError("Unsupported --lock-manifest schema")
        checks = {
            "locked targets": (
                sha256_file(args.targets),
                lock["assets"]["locked_targets"]["sha256"],
            ),
            "stock": (sha256_file(args.stock), lock["assets"]["stock"]["sha256"]),
            "model manifest": (
                sha256_file(args.manifest),
                lock["assets"]["model_manifest"]["sha256"],
            ),
            "runner": (
                sha256_file(Path(__file__)),
                lock["software"]["code"][
                    "experiments/weighted_astar_v1/run_weighted_astar_pilot.py"
                ]["sha256"],
            ),
            "search core": (
                sha256_file(Path(__file__).with_name("weighted_astar.py")),
                lock["software"]["code"][
                    "experiments/weighted_astar_v1/weighted_astar.py"
                ]["sha256"],
            ),
        }
        mismatches = {
            name: {"actual": actual, "locked": expected}
            for name, (actual, expected) in checks.items()
            if actual != expected
        }
        if mismatches:
            raise RuntimeError(f"Locked input/code mismatch: {mismatches}")
        frozen = lock["frozen_pipeline"]["stage_1"]
        frozen_config = {
            "weight": args.weight,
            "heuristic": args.heuristic,
            "step_penalty": args.step_penalty,
            "branch_mode": args.branch_mode,
            "probability_mode": args.probability_mode,
            "max_expansion_requests": args.max_expansion_requests,
            "max_depth": args.max_depth or None,
            "time_limit_seconds": args.time_limit_seconds,
        }
        config_mismatches = {
            key: {"actual": value, "locked": frozen.get(key)}
            for key, value in frozen_config.items()
            if value != frozen.get(key)
        }
        if config_mismatches:
            raise RuntimeError(f"Frozen stage-1 configuration mismatch: {config_mismatches}")
        if args.claim_policy != "LOCKED_PAROUTES_N5_EVALUATION":
            raise RuntimeError("A lock manifest requires the locked evaluation claim policy")
        lock_manifest_sha256 = sha256_file(args.lock_manifest)
    run_config = {
        "claim_policy": args.claim_policy,
        "algorithm": "AND-state Weighted A*",
        "priority": "g + weight * h",
        "weight": args.weight,
        "heuristic": args.heuristic,
        "heuristic_definition": (
            "sum(heavy_atoms/12 + 0.35*rings + 0.15*stereo) over unsolved molecules"
            if args.heuristic == "complexity"
            else "constant_zero"
        ),
        "optimality_claim": (
            "none; the complexity heuristic is an uncalibrated development heuristic"
            if args.heuristic == "complexity"
            else "uniform-cost ordering under the configured action cost"
        ),
        "reaction_cost": "negative_log_policy_probability",
        "step_penalty": args.step_penalty,
        "max_expansions": args.max_expansions,
        "max_expansion_requests": args.max_expansion_requests,
        "max_depth": args.max_depth or None,
        "time_limit_seconds": args.time_limit_seconds,
        "seed": args.seed,
        "branch_mode": args.branch_mode,
        "probability_mode": args.probability_mode,
        "ranking_mode": args.ranking_mode,
        "selected_target_ids": [str(row["target_id"]) for row in target_rows],
        "max_targets": len(target_rows),
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "targets_sha256": sha256_file(args.targets),
        "stock_sha256": sha256_file(args.stock),
        "stock_unique_canonical": stock_audit["unique_canonical"],
        "manifest_fingerprint": expander.manifest["fingerprint"],
        "model_manifest_sha256": sha256_file(args.manifest),
        "cache_namespace": expander.namespace,
        "lock_manifest": (
            {"path": str(args.lock_manifest), "sha256": lock_manifest_sha256}
            if args.lock_manifest is not None
            else None
        ),
        "runner_sha256": sha256_file(Path(__file__)),
        "search_core_sha256": sha256_file(Path(__file__).with_name("weighted_astar.py")),
        "expander_sha256": sha256_file(
            Path(__file__).with_name("single_step_expander.py")
        ),
        "budget_definition": (
            "Every expander request counts, including persistent-cache hits."
        ),
        "cache_policy": (
            "shard_local_persistent_cache"
            if args.claim_policy == "LOCKED_PAROUTES_N5_EVALUATION"
            else (
                "standard_full_evaluation_shard_persistent_cache"
                if args.claim_policy
                in (
                    "STANDARD_PAROUTES_N5_FINAL_EVALUATION",
                    "STANDARD_CHEMBL1000_FROZEN_GENERALIZATION_EVALUATION",
                )
                else "development_shared_persistent_cache"
            )
        ),
    }
    run_config["run_fingerprint"] = stable_hash(run_config)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    completed: list[dict[str, Any]] = []
    processed_this_invocation = 0
    for position, target_row in enumerate(target_rows, start=1):
        target_id = str(target_row["target_id"])
        output_path = args.output_dir / "targets" / f"{target_id}.json"
        if output_path.exists() and not args.overwrite:
            existing = json.loads(output_path.read_text(encoding="utf-8"))
            if existing.get("run_fingerprint") != run_config["run_fingerprint"]:
                raise RuntimeError(
                    f"Existing result has different run configuration: {output_path}"
                )
            completed.append(existing)
            print(f"resumed={position}/{len(target_rows)} target={target_id}", flush=True)
            continue

        if args.stop_after and processed_this_invocation >= args.stop_after:
            print(
                f"stopped_after={processed_this_invocation} new records; "
                "rerun without --stop-after to resume",
                flush=True,
            )
            break

        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        target = canonical_molecule(target_row["product_smiles"])
        if not target:
            raise ValueError(f"Invalid target SMILES: {target_id}")
        searcher = WeightedAStar(
            expand=expander.expand,
            stock=stock,
            weight=args.weight,
            step_penalty=args.step_penalty,
            max_expansions=args.max_expansions,
            max_expansion_requests=args.max_expansion_requests,
            max_depth=args.max_depth or None,
            time_limit_seconds=args.time_limit_seconds,
            heuristic=args.heuristic,
        )
        result = searcher.search(target)
        record = {
            "schema": "dgta-weighted-astar-pilot-target-v1",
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
        processed_this_invocation += 1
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
