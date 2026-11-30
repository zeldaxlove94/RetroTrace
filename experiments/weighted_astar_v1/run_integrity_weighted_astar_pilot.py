#!/usr/bin/env python3
"""Run the Phase-36 integrity-corrected AND-state Weighted A* evaluation."""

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

from integrity_expander import IntegrityConstrainedSingleStepExpander
from single_step_expander import canonical_molecule
from weighted_astar import WeightedAStar, load_stock


CLAIM_POLICIES = (
    "PHASE36_INTEGRITY_ENGINEERING_SMOKE_ONLY",
    "PHASE36_INTEGRITY_CORRECTED_CONFIRMATORY500_REEVALUATION",
    "PHASE36_INTEGRITY_CORRECTED_PAROUTES_N5_FINAL",
    "PHASE36_INTEGRITY_CORRECTED_CHEMBL1000_FINAL",
)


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
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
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
    parser.add_argument("--legacy-cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--claim-policy", choices=CLAIM_POLICIES, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-targets", type=int, required=True)
    parser.add_argument("--target-id", action="append", default=[])
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--stop-after", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def summarize(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    successes = [row for row in rows if row["result"]["success"]]
    elapsed = [float(row["result"]["metrics"]["elapsed_seconds"]) for row in rows]
    requests = [int(row["result"]["metrics"]["expansion_requests"]) for row in rows]
    route_lengths = [int(row["result"]["route_reactions"]) for row in successes]
    terminations = Counter(str(row["result"]["termination"]) for row in rows)
    integrity_keys = (
        "filtered_cache_hits",
        "legacy_raw_cache_hits",
        "raw_branch_candidates",
        "rejected_branch_candidates",
    )
    integrity_totals = {
        key: sum(
            int(row["result"]["integrity_filter_metrics"].get(key, 0))
            for row in rows
        )
        for key in integrity_keys
    }
    return {
        "schema": "dgta-phase36-integrity-weighted-astar-summary-v1",
        "claim_policy": config["claim_policy"],
        "run_config": config,
        "counts": {
            "completed": len(rows),
            "heavy_element_conserved_stock_connected_route": len(successes),
        },
        "rates": {
            "heavy_element_conserved_stock_connected_route": (
                len(successes) / len(rows) if rows else 0.0
            )
        },
        "means": {
            "elapsed_seconds": mean(elapsed),
            "route_reactions": mean(route_lengths),
            "expansion_requests": mean(requests),
        },
        "totals": {
            "elapsed_seconds": sum(elapsed),
            "expansion_requests": sum(requests),
            **integrity_totals,
        },
        "terminations": dict(sorted(terminations.items())),
        "targets": [
            {
                "target_id": row["target"]["target_id"],
                "success": bool(row["result"]["success"]),
                "termination": row["result"]["termination"],
                "elapsed_seconds": row["result"]["metrics"]["elapsed_seconds"],
                "expansion_requests": row["result"]["metrics"]["expansion_requests"],
                "reaction_count": (
                    row["result"]["route_reactions"]
                    if row["result"]["success"]
                    else None
                ),
                "integrity_filter_metrics": row["result"][
                    "integrity_filter_metrics"
                ],
            }
            for row in rows
        ],
        "interpretation": (
            "Every selected route action passed a necessary heavy-element atom-source "
            "condition. Passing does not prove chemical feasibility."
        ),
    }


def main() -> None:
    args = parse_args()
    if args.max_targets <= 0:
        raise ValueError("--max-targets must be positive")
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid shard configuration")
    if args.stop_after < 0:
        raise ValueError("--stop-after must be non-negative")

    all_targets = [
        json.loads(line)
        for line in args.targets.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.target_id:
        requested = set(args.target_id)
        selected = [row for row in all_targets if str(row.get("target_id")) in requested]
        found = {str(row.get("target_id")) for row in selected}
        if found != requested:
            raise ValueError(f"Requested target IDs not found: {sorted(requested - found)}")
    else:
        universe = all_targets[: args.max_targets]
        selected = [
            row
            for position, row in enumerate(universe)
            if position % args.num_shards == args.shard_index
        ]
    if not selected:
        raise RuntimeError("No target records selected")

    stock, stock_audit = load_stock(args.stock)
    expander = IntegrityConstrainedSingleStepExpander(
        manifest_path=args.manifest,
        cache_dir=args.cache_dir,
        legacy_cache_dir=args.legacy_cache_dir,
        device=args.device,
        atom_threshold=0.85,
        candidates_per_branch=5,
        num_beams=5,
        max_input_length=1024,
        max_new_tokens=256,
        branch_mode="dual",
        probability_mode="branch_balanced",
        ranking_mode="generator_score",
    )
    code_dir = Path(__file__).resolve().parent
    config = {
        "claim_policy": args.claim_policy,
        "algorithm": "AND-state Weighted A*",
        "priority": "g + 1.5 * complexity_h",
        "weight": 1.5,
        "heuristic": "complexity",
        "step_penalty": 0.0,
        "max_expansions": 100,
        "max_expansion_requests": 100,
        "max_depth": None,
        "time_limit_seconds": 300.0,
        "seed": 42,
        "branch_mode": "dual",
        "probability_mode": "branch_balanced",
        "ranking_mode": "generator_score",
        "integrity_mode": "heavy_element_conservation_v1",
        "route_success_definition": (
            "stock_connected_and_every_selected_action_passes_the_necessary_"
            "heavy_element_atom_source_condition"
        ),
        "selected_target_ids": [str(row["target_id"]) for row in selected],
        "max_targets": len(selected),
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "targets_sha256": sha256_file(args.targets),
        "stock_sha256": sha256_file(args.stock),
        "stock_unique_canonical": stock_audit["unique_canonical"],
        "model_manifest_sha256": sha256_file(args.manifest),
        "manifest_fingerprint": expander.manifest["fingerprint"],
        "cache_namespace": expander.namespace,
        "legacy_raw_cache": {
            "path": str(args.legacy_cache_dir),
            "namespace": expander.legacy_namespace,
            "reuse_scope": "raw_branch_candidates_only",
            "legacy_actions_reused": False,
        },
        "software": {
            name: sha256_file(code_dir / name)
            for name in (
                "run_integrity_weighted_astar_pilot.py",
                "integrity_expander.py",
                "single_step_expander.py",
                "weighted_astar.py",
                "ranking_policies.py",
            )
        },
        "budget_definition": "Every expander request counts, including cache reuse.",
    }
    config["run_fingerprint"] = stable_hash(config)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    completed: list[dict[str, Any]] = []
    processed = 0
    for position, target_row in enumerate(selected, start=1):
        target_id = str(target_row["target_id"])
        output_path = args.output_dir / "targets" / f"{target_id}.json"
        if output_path.exists() and not args.overwrite:
            existing = json.loads(output_path.read_text(encoding="utf-8"))
            if existing.get("run_fingerprint") != config["run_fingerprint"]:
                raise RuntimeError(f"Existing result configuration mismatch: {output_path}")
            completed.append(existing)
            print(f"resumed={position}/{len(selected)} target={target_id}", flush=True)
            continue
        if args.stop_after and processed >= args.stop_after:
            print(f"stopped_after={processed} new records", flush=True)
            break

        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        target = canonical_molecule(target_row["product_smiles"])
        if not target:
            raise ValueError(f"Invalid target SMILES: {target_id}")
        before = expander.integrity_metrics()
        searcher = WeightedAStar(
            expand=expander.expand,
            stock=stock,
            weight=1.5,
            step_penalty=0.0,
            max_expansions=100,
            max_expansion_requests=100,
            max_depth=None,
            time_limit_seconds=300.0,
            heuristic="complexity",
        )
        result = searcher.search(target)
        after = expander.integrity_metrics()
        result["integrity_filter_metrics"] = {
            key: int(after[key] - before[key]) for key in before
        }
        record = {
            "schema": "dgta-phase36-integrity-weighted-astar-target-v1",
            "claim_policy": args.claim_policy,
            "run_fingerprint": config["run_fingerprint"],
            "target": {
                "target_id": target_id,
                "product_smiles": target,
                "source_index": target_row.get("source_index"),
                "shard_position": position,
            },
            "result": result,
        }
        atomic_json(output_path, record)
        completed.append(record)
        processed += 1
        atomic_json(args.output_dir / "summary.json", summarize(completed, config))
        print(
            f"completed={position}/{len(selected)} target={target_id} "
            f"success={result['success']} termination={result['termination']} "
            f"requests={result['metrics']['expansion_requests']} "
            f"legacy_raw_hits={result['integrity_filter_metrics']['legacy_raw_cache_hits']} "
            f"rejected={result['integrity_filter_metrics']['rejected_branch_candidates']} "
            f"elapsed={result['metrics']['elapsed_seconds']:.1f}s",
            flush=True,
        )
        del searcher
        gc.collect()
        torch.cuda.empty_cache()

    summary = summarize(completed, config)
    atomic_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
