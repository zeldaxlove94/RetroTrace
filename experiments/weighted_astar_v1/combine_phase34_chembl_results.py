#!/usr/bin/env python3
"""Strictly combine frozen Phase-34 ChEMBL-1000 search shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def wilson(successes: int, records: int, z: float = 1.959963984540054) -> list[float] | None:
    if records == 0:
        return None
    probability = successes / records
    denominator = 1.0 + z * z / records
    center = (probability + z * z / (2.0 * records)) / denominator
    margin = z * math.sqrt(
        probability * (1.0 - probability) / records + z * z / (4.0 * records * records)
    ) / denominator
    return [center - margin, center + margin]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    successes = [row for row in rows if row["success"]]
    requests = [int(row["logical_requests"]) for row in rows]
    elapsed = [float(row["elapsed_seconds"]) for row in rows]
    reactions = [float(row["reaction_count"]) for row in successes]
    return {
        "records": len(rows),
        "stock_connected_routes": len(successes),
        "success_rate": len(successes) / len(rows) if rows else None,
        "wilson_95ci": wilson(len(successes), len(rows)),
        "logical_requests": {
            "total": sum(requests),
            "mean": sum(requests) / len(requests) if requests else None,
            "successes_per_1000": (
                len(successes) / sum(requests) * 1000.0 if sum(requests) else None
            ),
        },
        "request_budget_curve": {
            str(budget): {
                "successes": sum(
                    row["success"] and int(row["logical_requests"]) <= budget
                    for row in rows
                ),
                "success_rate": (
                    sum(
                        row["success"] and int(row["logical_requests"]) <= budget
                        for row in rows
                    )
                    / len(rows)
                    if rows
                    else None
                ),
            }
            for budget in (1, 5, 10, 20, 50, 100)
        },
        "elapsed_seconds": {
            "total_gpu_seconds": sum(elapsed),
            "mean_per_target": sum(elapsed) / len(elapsed) if elapsed else None,
        },
        "mean_reactions_success": sum(reactions) / len(reactions) if reactions else None,
        "terminations": dict(sorted(Counter(row["termination"] for row in rows).items())),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze-manifest", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--stage-dir", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--expected-records", type=int, required=True)
    parser.add_argument("--expected-shard-records", type=int, required=True)
    parser.add_argument("--claim-policy", required=True)
    parser.add_argument("--run-role", choices=("pilot100", "full1000"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-target", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    freeze = json.loads(args.freeze_manifest.read_text(encoding="utf-8"))
    if freeze.get("schema") != "dgta-phase34-chembl1000-freeze-v1":
        raise RuntimeError("Unsupported Phase-34 freeze manifest")
    target_rows = [
        json.loads(line)
        for line in args.targets.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(target_rows) != args.expected_records:
        raise RuntimeError(f"Expected {args.expected_records} target rows")
    target_ids = [str(row["target_id"]) for row in target_rows]
    if len(set(target_ids)) != len(target_ids):
        raise RuntimeError("Duplicate target IDs")

    frozen_target = (
        freeze["assets"]["targets"]
        if args.run_role == "full1000"
        else freeze["assets"]["pilot100_targets"]
    )
    target_sha = sha256_file(args.targets)
    if target_sha != frozen_target["sha256"]:
        raise RuntimeError("Target JSONL hash differs from the frozen manifest")

    expected = freeze["configuration"]
    stock_sha = freeze["assets"]["stock"]["sha256"]
    results: dict[str, dict[str, Any]] = {}
    sources = []
    for shard in range(args.num_shards):
        summary_path = args.stage_dir / f"shard_{shard}_of_{args.num_shards}" / "raw_runner" / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("schema") != "dgta-weighted-astar-pilot-summary-v1":
            raise RuntimeError(f"Unexpected runner schema for shard {shard}")
        if int(summary["counts"]["completed"]) != args.expected_shard_records:
            raise RuntimeError(f"Shard {shard} is incomplete")
        config = summary["run_config"]
        checks = {
            "claim_policy": args.claim_policy,
            "weight": expected["weight"],
            "heuristic": expected["heuristic"],
            "step_penalty": expected["step_penalty"],
            "branch_mode": expected["branch_mode"],
            "probability_mode": expected["probability_mode"],
            "ranking_mode": expected["ranking_mode"],
            "max_expansions": expected["max_expansions"],
            "max_expansion_requests": expected["max_expansion_requests"],
            "time_limit_seconds": expected["time_limit_seconds"],
            "seed": expected["seed"],
            "num_shards": args.num_shards,
            "shard_index": shard,
            "targets_sha256": target_sha,
            "stock_sha256": stock_sha,
            "runner_sha256": freeze["software"]["runner"]["sha256"],
            "search_core_sha256": freeze["software"]["search_core"]["sha256"],
            "expander_sha256": freeze["software"]["expander"]["sha256"],
            "manifest_fingerprint": freeze["assets"]["model_manifest"]["fingerprint"],
            "model_manifest_sha256": freeze["assets"]["model_manifest"]["sha256"],
        }
        mismatch = {
            key: {"actual": config.get(key), "expected": value}
            for key, value in checks.items()
            if config.get(key) != value
        }
        if mismatch:
            raise RuntimeError(f"Shard {shard} configuration mismatch: {mismatch}")
        for row in summary["targets"]:
            target_id = str(row["target_id"])
            if target_id in results:
                raise RuntimeError(f"Duplicate result: {target_id}")
            results[target_id] = {
                "target_id": target_id,
                "success": bool(row["stock_connected"]),
                "termination": str(row["termination"]),
                "elapsed_seconds": float(row["elapsed_seconds"]),
                "logical_requests": int(row["expansion_requests"]),
                "reaction_count": row.get("reaction_count"),
                "training_product_overlap": target_id
                in set(freeze["training_overlap"]["target_ids"]),
                "shard": shard,
            }
        sources.append(
            {"shard": shard, "path": str(summary_path), "sha256": sha256_file(summary_path)}
        )

    if set(results) != set(target_ids):
        missing = sorted(set(target_ids) - set(results))
        extra = sorted(set(results) - set(target_ids))
        raise RuntimeError(f"Coverage mismatch: missing={missing[:5]}, extra={extra[:5]}")
    ordered = [results[target_id] for target_id in target_ids]
    overlap = [row for row in ordered if row["training_product_overlap"]]
    non_overlap = [row for row in ordered if not row["training_product_overlap"]]
    output = {
        "schema": "dgta-phase34-chembl1000-combined-v1",
        "claim_policy": args.claim_policy,
        "run_role": args.run_role,
        "sources": {
            "freeze_manifest": {
                "path": str(args.freeze_manifest),
                "sha256": sha256_file(args.freeze_manifest),
            },
            "targets": {"path": str(args.targets), "sha256": target_sha},
            "shards": sources,
        },
        "configuration": expected,
        "results": {
            "all": summarize(ordered),
            "training_non_overlap": summarize(non_overlap),
            "training_overlap": summarize(overlap),
        },
        "interpretation": (
            "The overlap split was declared before any Phase-34 search. All targets "
            "remain in the primary result; the one-target overlap stratum is descriptive only."
        ),
    }
    atomic_text(args.output, json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    atomic_text(
        args.per_target,
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ordered),
    )
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
