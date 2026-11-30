#!/usr/bin/env python3
"""Strictly combine four full-PaRoutes n5 final Stage-1 shards."""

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
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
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


def wilson(successes: int, records: int, z: float = 1.959963984540054) -> list[float]:
    probability = successes / records
    denominator = 1.0 + z * z / records
    center = (probability + z * z / (2.0 * records)) / denominator
    margin = z * math.sqrt(
        probability * (1.0 - probability) / records + z * z / (4.0 * records * records)
    ) / denominator
    return [center - margin, center + margin]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-target", type=Path, required=True)
    parser.add_argument("--expected-records", type=int, default=10000)
    parser.add_argument("--expected-shard-records", type=int, default=2500)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    freeze_path = args.root / "freeze_manifest.json"
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if freeze.get("schema") != "dgta-paroutes-n5-full-final-freeze-v1":
        raise RuntimeError("Unsupported full n5 freeze manifest")
    targets_path = args.root / "targets.jsonl"
    expected_target_sha = freeze["assets"]["jsonl_targets"]["sha256"]
    if sha256_file(targets_path) != expected_target_sha:
        raise RuntimeError("Full n5 target JSONL hash mismatch")
    target_rows = [
        json.loads(line)
        for line in targets_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(target_rows) != args.expected_records:
        raise RuntimeError(f"Expected {args.expected_records} targets")
    target_ids = [str(row["target_id"]) for row in target_rows]
    if len(set(target_ids)) != len(target_ids):
        raise RuntimeError("Duplicate IDs in full target set")

    expected_config = freeze["configuration"]
    results: dict[str, dict[str, Any]] = {}
    sources = []
    for shard in range(4):
        summary_path = args.root / "stage1" / f"shard_{shard}_of_4" / "raw_runner" / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("schema") != "dgta-weighted-astar-pilot-summary-v1":
            raise RuntimeError(f"Unexpected Stage-1 schema for shard {shard}")
        config = summary["run_config"]
        checks = {
            "claim_policy": "STANDARD_PAROUTES_N5_FINAL_EVALUATION",
            "weight": expected_config["weight"],
            "heuristic": expected_config["heuristic"],
            "step_penalty": expected_config["step_penalty"],
            "branch_mode": expected_config["branch_mode"],
            "probability_mode": expected_config["probability_mode"],
            "ranking_mode": expected_config["ranking_mode"],
            "max_expansions": expected_config["max_expansions"],
            "max_expansion_requests": expected_config["max_expansion_requests"],
            "time_limit_seconds": expected_config["time_limit_seconds"],
            "seed": expected_config["seed"],
            "num_shards": 4,
            "shard_index": shard,
            "targets_sha256": expected_target_sha,
            "stock_sha256": freeze["assets"]["stock"]["sha256"],
        }
        mismatch = {
            key: {"actual": config.get(key), "expected": value}
            for key, value in checks.items()
            if config.get(key) != value
        }
        if mismatch:
            raise RuntimeError(f"Shard {shard} configuration mismatch: {mismatch}")
        if summary["counts"]["completed"] != args.expected_shard_records:
            raise RuntimeError(f"Shard {shard} is incomplete")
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
                "shard": shard,
            }
        sources.append({"shard": shard, "path": str(summary_path), "sha256": sha256_file(summary_path)})

    if set(results) != set(target_ids):
        missing = sorted(set(target_ids) - set(results))
        extra = sorted(set(results) - set(target_ids))
        raise RuntimeError(f"Full n5 result coverage mismatch: missing={missing[:5]}, extra={extra[:5]}")
    ordered = [results[target_id] for target_id in target_ids]
    successes = [row for row in ordered if row["success"]]
    requests = [row["logical_requests"] for row in ordered]
    elapsed = [row["elapsed_seconds"] for row in ordered]
    terminations = Counter(row["termination"] for row in ordered)
    output = {
        "schema": "dgta-paroutes-n5-full-final-stage1-summary-v1",
        "claim_policy": "STANDARD_PAROUTES_N5_FINAL_EVALUATION",
        "sources": {
            "freeze_manifest": {"path": str(freeze_path), "sha256": sha256_file(freeze_path)},
            "targets": {"path": str(targets_path), "sha256": sha256_file(targets_path)},
            "shards": sources,
        },
        "configuration": expected_config,
        "results": {
            "records": len(ordered),
            "stock_connected_routes": len(successes),
            "success_rate": len(successes) / len(ordered),
            "wilson_95ci": wilson(len(successes), len(ordered)),
            "logical_requests": {
                "total": sum(requests),
                "mean": sum(requests) / len(requests),
                "successes_per_1000": len(successes) / sum(requests) * 1000.0,
            },
            "elapsed_seconds": {
                "total_gpu_seconds": sum(elapsed),
                "mean_per_target": sum(elapsed) / len(elapsed),
            },
            "mean_reactions_success": (
                sum(float(row["reaction_count"]) for row in successes) / len(successes)
                if successes
                else None
            ),
            "terminations": dict(sorted(terminations.items())),
        },
        "next_stage": (
            "Freeze the failed target IDs from this output before launching global and "
            "branch-conditional Retro*-0 fallback."
        ),
        "interpretation": (
            "This is the final frozen Stage-1 result on the complete standard target set; "
            "no parameter may be changed from its outcome."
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
