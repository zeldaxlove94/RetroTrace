#!/usr/bin/env python3
"""Validate and summarize the paired Confirmatory-100 cold-start timing run."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import statistics
import tempfile
from pathlib import Path
from typing import Any


METHODS = ("weighted", "meea", "mcts")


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


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile requires values")
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def bootstrap_mean_ci(values: list[float], seed: int = 20261019) -> list[float]:
    generator = random.Random(seed)
    samples = []
    for _ in range(10000):
        draw = [values[generator.randrange(len(values))] for _ in values]
        samples.append(statistics.fmean(draw))
    return [percentile(samples, 0.025), percentile(samples, 0.975)]


def exact_mcnemar(first_only: int, second_only: int) -> float:
    discordant = first_only + second_only
    if discordant == 0:
        return 1.0
    tail = sum(
        math.comb(discordant, index) for index in range(min(first_only, second_only) + 1)
    ) / (2**discordant)
    return min(1.0, 2.0 * tail)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-target-csv", type=Path, required=True)
    parser.add_argument("--expected-records", type=int, default=100)
    return parser.parse_args()


def validate_config(method: str, config: dict[str, Any]) -> None:
    expected = {
        "seed": 42,
        "branch_mode": "dual",
        "probability_mode": "branch_balanced",
        "ranking_mode": "generator_score",
        "time_limit_seconds": 300.0,
    }
    if method == "weighted":
        expected.update(
            {
                "weight": 1.5,
                "heuristic": "complexity",
                "max_expansion_requests": 100,
            }
        )
    elif method == "meea":
        expected.update(
            {
                "simulations": 100,
                "cpuct": 4.0,
                "heuristic": "complexity",
                "max_expansion_requests": 100,
            }
        )
    else:
        expected.update({"model_call_limit": 100, "stop_on_first_solution": True})
    mismatches = {
        key: {"actual": config.get(key), "expected": value}
        for key, value in expected.items()
        if config.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"{method} frozen configuration mismatch: {mismatches}")


def normalized_rows(method: str, summary: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for row in summary["targets"]:
        success = bool(row.get("stock_connected", row.get("success", False)))
        requests = (
            row.get("syntheseus_model_calls")
            if method == "mcts"
            else row.get("expansion_requests")
        )
        rows.append(
            {
                "target_id": str(row["target_id"]),
                "success": success,
                "elapsed_seconds": float(row["elapsed_seconds"]),
                "logical_requests": int(requests or 0),
            }
        )
    return rows


def load_method(root: Path, method: str, expected_ids: set[str]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    source_files = []
    wall_seconds = 0
    cache_hits = 0
    for shard in range(2):
        shard_root = root / method / f"shard_{shard}_of_2"
        marker_path = shard_root / "cold_start_marker.json"
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        if marker.get("initial_cache_files") != 0:
            raise RuntimeError(f"Non-empty initial cache for {method} shard {shard}")
        summary_path = shard_root / "raw_runner" / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        validate_config(method, summary["run_config"])
        shard_rows = normalized_rows(method, summary)
        if len(shard_rows) != 50 and len(expected_ids) == 100:
            raise RuntimeError(f"Expected 50 records for {method} shard {shard}")
        rows.extend(shard_rows)
        wall_path = shard_root / "invocation_wall_time.json"
        wall = json.loads(wall_path.read_text(encoding="utf-8"))
        wall_seconds = max(wall_seconds, int(wall["wall_seconds"]))
        totals = summary.get("totals", {})
        cache_hits += int(
            totals.get("dgta_persistent_cache_hits", totals.get("persistent_cache_hits", 0))
        )
        source_files.append(
            {
                "shard": shard,
                "summary": str(summary_path),
                "summary_sha256": sha256_file(summary_path),
                "cold_start_marker_sha256": sha256_file(marker_path),
                "wall_time_sha256": sha256_file(wall_path),
            }
        )
    ids = [row["target_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError(f"Duplicate target results for {method}")
    if set(ids) != expected_ids:
        raise RuntimeError(f"Target-set mismatch for {method}")
    elapsed = [row["elapsed_seconds"] for row in rows]
    requests = [row["logical_requests"] for row in rows]
    successes = sum(row["success"] for row in rows)
    return {
        "rows": {row["target_id"]: row for row in rows},
        "sources": source_files,
        "summary": {
            "records": len(rows),
            "successes": successes,
            "success_rate": successes / len(rows),
            "search_elapsed_seconds": {
                "total": sum(elapsed),
                "mean": statistics.fmean(elapsed),
                "median": statistics.median(elapsed),
                "p25": percentile(elapsed, 0.25),
                "p75": percentile(elapsed, 0.75),
                "p90": percentile(elapsed, 0.90),
                "max": max(elapsed),
            },
            "logical_requests": {
                "total": sum(requests),
                "mean": statistics.fmean(requests),
                "median": statistics.median(requests),
            },
            "persistent_cache_hits": cache_hits,
            "two_shard_wall_seconds": wall_seconds,
            "successes_per_search_gpu_hour": successes / (sum(elapsed) / 3600.0),
        },
    }


def main() -> None:
    args = parse_args()
    manifest_path = args.root / "freeze_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "dgta-confirm100-cold-timing-freeze-v1":
        raise RuntimeError("Unsupported freeze manifest")
    target_path = args.root / "targets.jsonl"
    if sha256_file(target_path) != manifest["output"]["targets"]["sha256"]:
        raise RuntimeError("Frozen timing targets hash mismatch")
    targets = [
        json.loads(line)
        for line in target_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(targets) != args.expected_records:
        raise RuntimeError(f"Expected {args.expected_records} timing targets")
    ordered_ids = [str(row["target_id"]) for row in targets]
    expected_ids = set(ordered_ids)
    methods = {method: load_method(args.root, method, expected_ids) for method in METHODS}

    comparisons = {}
    weighted = methods["weighted"]["rows"]
    for other_method in ("meea", "mcts"):
        other = methods[other_method]["rows"]
        elapsed_diff = [
            weighted[target]["elapsed_seconds"] - other[target]["elapsed_seconds"]
            for target in ordered_ids
        ]
        request_diff = [
            weighted[target]["logical_requests"] - other[target]["logical_requests"]
            for target in ordered_ids
        ]
        weighted_only = sum(
            weighted[target]["success"] and not other[target]["success"]
            for target in ordered_ids
        )
        other_only = sum(
            other[target]["success"] and not weighted[target]["success"]
            for target in ordered_ids
        )
        comparisons[f"weighted_vs_{other_method}"] = {
            "elapsed_difference_seconds_weighted_minus_other": {
                "mean": statistics.fmean(elapsed_diff),
                "median": statistics.median(elapsed_diff),
                "bootstrap_95ci_mean": bootstrap_mean_ci(elapsed_diff),
            },
            "request_difference_weighted_minus_other": {
                "mean": statistics.fmean(request_diff),
                "median": statistics.median(request_diff),
                "bootstrap_95ci_mean": bootstrap_mean_ci(request_diff, seed=20261020),
            },
            "paired_success": {
                "weighted_only": weighted_only,
                "other_only": other_only,
                "exact_mcnemar_p": exact_mcnemar(weighted_only, other_only),
            },
        }

    output = {
        "schema": "dgta-confirm100-cold-timing-summary-v1",
        "claim_policy": (
            "POST_HOC_APPLICATION_COLD_START_TIMING_ONLY; Confirmatory-500 success "
            "results remain authoritative"
        ),
        "protocol": {
            "records": len(targets),
            "seed": 42,
            "gpu_shards": 2,
            "cache": (
                "empty method-and-shard-isolated application cache at start; "
                "within-run memoization allowed"
            ),
            "elapsed": "per-target search time; one-time model loading excluded",
            "limits": (
                "OS page cache and concurrent host load are not forcibly cleared; "
                "two identical A800 GPUs run matched shards"
            ),
        },
        "sources": {
            "freeze_manifest": {
                "path": str(manifest_path),
                "sha256": sha256_file(manifest_path),
            },
            "targets": {"path": str(target_path), "sha256": sha256_file(target_path)},
            "methods": {method: methods[method]["sources"] for method in METHODS},
        },
        "methods": {method: methods[method]["summary"] for method in METHODS},
        "paired_comparisons": comparisons,
        "interpretation_policy": (
            "Use this subset for timing and resource evidence only. Do not replace or "
            "retune against the frozen 500-target success-rate comparison."
        ),
    }
    atomic_text(args.output, json.dumps(output, indent=2, ensure_ascii=False) + "\n")

    args.per_target_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.per_target_csv.open("w", encoding="utf-8", newline="") as stream:
        fieldnames = ["target_id"] + [
            f"{method}_{field}"
            for method in METHODS
            for field in ("success", "elapsed_seconds", "logical_requests")
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for target_id in ordered_ids:
            row: dict[str, Any] = {"target_id": target_id}
            for method in METHODS:
                for field in ("success", "elapsed_seconds", "logical_requests"):
                    row[f"{method}_{field}"] = methods[method]["rows"][target_id][field]
            writer.writerow(row)
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
