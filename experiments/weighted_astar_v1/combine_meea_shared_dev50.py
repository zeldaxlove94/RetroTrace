#!/usr/bin/env python3
"""Validate and combine two MEEA*-style development-pilot shards."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any


SUMMARY_SCHEMA = "dgta-meea-shared-heuristic-pilot-summary-v1"
OUTPUT_SCHEMA = "dgta-meea-shared-heuristic-dev50-combined-v1"
CLAIM_POLICY = "PAROUTES_DEVELOPMENT_PILOT_ONLY"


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
    parser.add_argument("--expected-records", type=int, default=50)
    parser.add_argument("--expected-claim-policy", default=CLAIM_POLICY)
    parser.add_argument("--output-schema", default=OUTPUT_SCHEMA)
    parser.add_argument("--lock-manifest", type=Path)
    parser.add_argument("--expected-seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    require_equal("summary count", len(args.summary), 2)
    target_rows = [
        json.loads(line)
        for line in args.targets.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    require_equal("development target count", len(target_rows), args.expected_records)
    target_hash = sha256_file(args.targets)
    lock_source = None
    if args.lock_manifest is not None:
        lock = read_json(args.lock_manifest)
        require_equal(
            "lock manifest schema",
            lock.get("schema"),
            "dgta-paroutes-simplified-policy-confirm-manifest-v1",
        )
        require_equal(
            "lock target hash", lock["assets"]["targets"]["sha256"], target_hash
        )
        require_equal(
            "lock target records",
            int(lock["assets"]["targets"]["records"]),
            args.expected_records,
        )
        lock_source = {
            "path": str(args.lock_manifest),
            "sha256": sha256_file(args.lock_manifest),
        }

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
        require_equal(f"{path} algorithm", config.get("algorithm"), "MEEA*-style shared-heuristic")
        require_equal(f"{path} reproduction claim", config.get("reproduction_claim"), "controlled adaptation; not MEEA*-PC")
        require_equal(f"{path} target hash", config.get("targets_sha256"), target_hash)
        require_equal(f"{path} num_shards", int(config["num_shards"]), 2)
        require_equal(f"{path} simulations", int(config["simulations"]), 100)
        require_equal(f"{path} cpuct", float(config["cpuct"]), 4.0)
        require_equal(f"{path} heuristic", config["heuristic"], "complexity")
        require_equal(f"{path} step penalty", float(config["step_penalty"]), 0.0)
        require_equal(f"{path} expansion limit", int(config["max_expansions"]), 100)
        require_equal(
            f"{path} request limit", int(config["max_expansion_requests"]), 100
        )
        require_equal(f"{path} time limit", float(config["time_limit_seconds"]), 300.0)
        require_equal(f"{path} branch mode", config["branch_mode"], "dual")
        require_equal(
            f"{path} probabilities", config["probability_mode"], "branch_balanced"
        )
        require_equal(f"{path} ranking", config["ranking_mode"], "generator_score")
        require_equal(f"{path} seed", int(config["seed"]), args.expected_seed)
        shard = int(config["shard_index"])
        if shard in summaries_by_shard:
            raise RuntimeError(f"Duplicate shard index: {shard}")
        summaries_by_shard[shard] = summary
        source_hashes[str(shard)] = sha256_file(path)
    require_equal("shard indices", set(summaries_by_shard), {0, 1})

    summaries = [summaries_by_shard[0], summaries_by_shard[1]]
    stable_keys = [
        "algorithm",
        "reproduction_claim",
        "priority",
        "simulations",
        "cpuct",
        "heuristic",
        "heuristic_definition",
        "path_consistency_value_model",
        "reaction_cost",
        "step_penalty",
        "max_expansions",
        "max_expansion_requests",
        "max_depth",
        "time_limit_seconds",
        "seed",
        "branch_mode",
        "probability_mode",
        "ranking_mode",
        "candidates_per_branch",
        "num_beams",
        "targets_sha256",
        "stock_sha256",
        "stock_unique_canonical",
        "manifest_fingerprint",
        "cache_namespace",
        "runner_sha256",
        "search_core_sha256",
        "budget_definition",
        "cache_policy",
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
    combined_targets: list[dict[str, Any]] = []
    for shard, summary in enumerate(summaries):
        expected_ids = expected_by_shard[shard]
        require_equal(
            f"shard {shard} configured target count",
            int(summary["run_config"]["max_targets"]),
            len(expected_ids),
        )
        require_equal(
            f"shard {shard} selected IDs",
            list(summary["run_config"]["selected_target_ids"]),
            expected_ids,
        )
        rows = list(summary["targets"])
        require_equal(
            f"shard {shard} result order",
            [str(row["target_id"]) for row in rows],
            expected_ids,
        )
        require_equal(f"shard {shard} completed", len(rows), len(expected_ids))
        require_equal(
            f"shard {shard} completed count",
            int(summary["counts"]["completed"]),
            len(expected_ids),
        )
        for row in rows:
            requests = int(row["expansion_requests"])
            if not 0 <= requests <= 100:
                raise RuntimeError(
                    f"Request budget violation for {row['target_id']}: {requests}"
                )
            combined_targets.append({**row, "shard_index": shard})

    order = {str(row["target_id"]): position for position, row in enumerate(target_rows)}
    combined_targets.sort(key=lambda row: order[str(row["target_id"])])
    counts = {
        key: sum(int(summary["counts"][key]) for summary in summaries)
        for key in ("completed", "stock_connected_route")
    }
    totals = {
        "elapsed_seconds": sum(
            float(summary["totals"]["elapsed_seconds"]) for summary in summaries
        ),
        "expansion_requests": sum(
            int(summary["totals"]["expansion_requests"]) for summary in summaries
        ),
        "expander_cache_misses": sum(
            int(summary["totals"]["expander_cache_misses"]) for summary in summaries
        ),
        "persistent_cache_hits": sum(
            int(summary["totals"]["persistent_cache_hits"]) for summary in summaries
        ),
        "lookahead_simulations": sum(
            int(summary["totals"]["lookahead_simulations"]) for summary in summaries
        ),
    }
    terminations: Counter[str] = Counter()
    for summary in summaries:
        terminations.update(
            {str(key): int(value) for key, value in summary["terminations"].items()}
        )
    records = counts["completed"]
    output = {
        "schema": args.output_schema,
        "claim_policy": args.expected_claim_policy,
        "records": records,
        "run_config": {key: summaries[0]["run_config"].get(key) for key in stable_keys},
        "counts": counts,
        "rates": {
            "stock_connected_route": counts["stock_connected_route"] / records
        },
        "means": {
            "elapsed_seconds": totals["elapsed_seconds"] / records,
            "route_reactions": weighted_mean(
                summaries, "route_reactions", "stock_connected_route"
            ),
            "expansion_requests": totals["expansion_requests"] / records,
            "lookahead_simulations": totals["lookahead_simulations"] / records,
        },
        "totals": totals,
        "terminations": dict(sorted(terminations.items())),
        "sources": {
            "targets": {"path": str(args.targets), "sha256": target_hash},
            "shard_summaries_sha256": source_hashes,
            "lock_manifest": lock_source,
        },
        "targets": combined_targets,
    }
    write_frozen(args.output, output)
    print(json.dumps(output, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
