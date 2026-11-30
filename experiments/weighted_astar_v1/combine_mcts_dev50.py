#!/usr/bin/env python3
"""Validate and combine the two frozen MCTS development-pilot shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


SUMMARY_SCHEMA = "dgta-syntheseus-mcts-pilot-summary-v1"
OUTPUT_SCHEMA = "dgta-syntheseus-mcts-dev50-combined-v1"
CLAIM_POLICY = "PAROUTES_DEVELOPMENT_MCTS_PILOT_ONLY"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def read_targets(path: Path, expected_records: int) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != expected_records:
        raise RuntimeError(
            f"Expected {expected_records} targets, found {len(rows)}"
        )
    return rows


def require_equal(label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise RuntimeError(f"{label} mismatch: actual={actual!r}, expected={expected!r}")


def weighted_mean(
    summaries: list[dict[str, Any]], mean_key: str, count_key: str
) -> float | None:
    numerator = 0.0
    denominator = 0
    for summary in summaries:
        count = int(summary["counts"][count_key])
        value = summary["means"].get(mean_key)
        if count and value is not None:
            numerator += float(value) * count
            denominator += count
    return numerator / denominator if denominator else None


def write_frozen(path: Path, value: dict[str, Any]) -> None:
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if path.exists():
        if path.read_bytes() != payload:
            raise RuntimeError(f"Frozen output differs from existing file: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--summary", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-stop-on-first-solution", action="store_true")
    parser.add_argument("--expected-records", type=int, default=50)
    parser.add_argument("--expected-claim-policy", default=CLAIM_POLICY)
    parser.add_argument("--output-schema", default=OUTPUT_SCHEMA)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    require_equal("summary count", len(args.summary), 2)
    target_rows = read_targets(args.targets, args.expected_records)
    expected_hash = sha256_file(args.targets)
    summaries_by_shard: dict[int, dict[str, Any]] = {}
    source_hashes: dict[str, str] = {}
    for path in args.summary:
        summary = read_json(path)
        require_equal(f"{path} schema", summary.get("schema"), SUMMARY_SCHEMA)
        require_equal(
            f"{path} claim policy",
            summary.get("claim_policy"),
            args.expected_claim_policy,
        )
        config = summary["run_config"]
        require_equal(f"{path} target hash", config.get("targets_sha256"), expected_hash)
        require_equal(f"{path} num_shards", int(config["num_shards"]), 2)
        require_equal(f"{path} request limit", int(config["model_call_limit"]), 100)
        require_equal(f"{path} time limit", float(config["time_limit_seconds"]), 300.0)
        require_equal(f"{path} ranking", config["ranking_mode"], "generator_score")
        require_equal(f"{path} probabilities", config["probability_mode"], "branch_balanced")
        if args.require_stop_on_first_solution:
            require_equal(
                f"{path} stop_on_first_solution",
                config.get("stop_on_first_solution"),
                True,
            )
        shard = int(config["shard_index"])
        if shard in summaries_by_shard:
            raise RuntimeError(f"Duplicate shard index: {shard}")
        summaries_by_shard[shard] = summary
        source_hashes[str(shard)] = sha256_file(path)
    require_equal("shard indices", set(summaries_by_shard), {0, 1})

    summaries = [summaries_by_shard[0], summaries_by_shard[1]]
    stable_keys = [
        "algorithm",
        "reward_function",
        "value_function",
        "value_constant",
        "policy",
        "policy_temperature",
        "bound_function",
        "bound_constant",
        "model_call_limit",
        "time_limit_seconds",
        "stop_on_first_solution",
        "seed",
        "branch_mode",
        "probability_mode",
        "ranking_mode",
        "targets_sha256",
        "stock_sha256",
        "manifest_fingerprint",
        "cache_namespace",
        "runner_sha256",
    ]
    for key in stable_keys:
        require_equal(
            f"cross-shard config {key}",
            summaries[1]["run_config"].get(key),
            summaries[0]["run_config"].get(key),
        )

    expected_by_shard = {
        shard: [
            str(row["target_id"])
            for position, row in enumerate(target_rows)
            if position % 2 == shard
        ]
        for shard in (0, 1)
    }
    targets: list[dict[str, Any]] = []
    for shard, summary in enumerate(summaries):
        rows = list(summary["targets"])
        actual_ids = [str(row["target_id"]) for row in rows]
        require_equal(f"shard {shard} target order", actual_ids, expected_by_shard[shard])
        require_equal(
            f"shard {shard} completed",
            len(rows),
            len(expected_by_shard[shard]),
        )
        require_equal(
            f"shard {shard} count",
            int(summary["counts"]["completed"]),
            len(expected_by_shard[shard]),
        )
        targets.extend({**row, "shard_index": shard} for row in rows)
    # Restore original development-file order after validating each modulo shard.
    order = {str(row["target_id"]): position for position, row in enumerate(target_rows)}
    targets.sort(key=lambda row: order[str(row["target_id"])])

    counts = {
        key: sum(int(summary["counts"][key]) for summary in summaries)
        for key in (
            "completed",
            "search_success",
            "stock_connected_route",
            "targets_over_request_limit",
        )
    }
    totals = {
        key: sum(float(summary["totals"][key]) for summary in summaries)
        for key in (
            "elapsed_seconds",
            "syntheseus_model_calls",
            "request_limit_overshoot",
            "dgta_model_calls",
            "dgta_persistent_cache_hits",
        )
    }
    # Restore integer-valued counters after generic summation.
    for key in (
        "syntheseus_model_calls",
        "request_limit_overshoot",
        "dgta_model_calls",
        "dgta_persistent_cache_hits",
    ):
        totals[key] = int(totals[key])
    records = counts["completed"]
    output = {
        "schema": args.output_schema,
        "claim_policy": args.expected_claim_policy,
        "records": records,
        "run_config": {
            key: summaries[0]["run_config"].get(key) for key in stable_keys
        },
        "counts": counts,
        "rates": {
            "search_success": counts["search_success"] / records,
            "stock_connected_route": counts["stock_connected_route"] / records,
        },
        "means": {
            "elapsed_seconds": totals["elapsed_seconds"] / records,
            "syntheseus_model_calls": totals["syntheseus_model_calls"] / records,
            "route_reactions": weighted_mean(
                summaries, "route_reactions", "stock_connected_route"
            ),
            "route_policy_cost": weighted_mean(
                summaries, "route_policy_cost", "stock_connected_route"
            ),
        },
        "totals": totals,
        "sources": {
            "targets": {"path": str(args.targets), "sha256": expected_hash},
            "shard_summaries_sha256": source_hashes,
        },
        "targets": targets,
    }
    write_frozen(args.output, output)
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
