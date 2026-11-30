#!/usr/bin/env python3
"""Strictly combine the two Phase-36 Confirmatory-500 shards."""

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


SUMMARY_SCHEMA = "dgta-phase36-integrity-weighted-astar-summary-v1"
CLAIM_POLICY = "PHASE36_INTEGRITY_CORRECTED_CONFIRMATORY500_REEVALUATION"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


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


def wilson(successes: int, total: int) -> list[float]:
    if total <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    radius = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return [center - radius, center + radius]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--shard", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target_rows = [
        json.loads(line)
        for line in args.targets.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    target_ids = [str(row["target_id"]) for row in target_rows]
    if len(target_ids) != 500 or len(set(target_ids)) != 500:
        raise RuntimeError("Expected exactly 500 unique frozen target IDs")

    if args.num_shards <= 0 or len(args.shard) != args.num_shards:
        raise RuntimeError("--shard count must equal --num-shards")
    documents = [load_json(path) for path in args.shard]
    by_id: dict[str, dict[str, Any]] = {}
    source_hashes = []
    reference_config = None
    ignored_config = {"selected_target_ids", "max_targets", "shard_index", "run_fingerprint"}
    expected_per_shard = [len(target_ids[shard::args.num_shards]) for shard in range(args.num_shards)]
    for shard, (path, document) in enumerate(zip(args.shard, documents)):
        if document.get("schema") != SUMMARY_SCHEMA:
            raise RuntimeError(f"Shard {shard} schema mismatch")
        if document.get("claim_policy") != CLAIM_POLICY:
            raise RuntimeError(f"Shard {shard} claim policy mismatch")
        if int(document["counts"]["completed"]) != expected_per_shard[shard]:
            raise RuntimeError(f"Shard {shard} is incomplete")
        config = document["run_config"]
        if config.get("num_shards") != args.num_shards or config.get("shard_index") != shard:
            raise RuntimeError(f"Shard {shard} configuration mismatch")
        expected_ids = target_ids[shard::args.num_shards]
        observed_ids = [str(row["target_id"]) for row in document["targets"]]
        if observed_ids != expected_ids:
            raise RuntimeError(f"Shard {shard} target order mismatch")
        comparable = {key: value for key, value in config.items() if key not in ignored_config}
        if reference_config is None:
            reference_config = comparable
        elif comparable != reference_config:
            raise RuntimeError("Frozen configurations differ across shards")
        for row in document["targets"]:
            target_id = str(row["target_id"])
            if target_id in by_id:
                raise RuntimeError(f"Duplicate target result: {target_id}")
            by_id[target_id] = row
        source_hashes.append({"path": str(path), "sha256": sha256_file(path)})

    if set(by_id) != set(target_ids):
        raise RuntimeError("Combined target set does not match frozen targets")
    rows = [by_id[target_id] for target_id in target_ids]
    successes = sum(bool(row["success"]) for row in rows)
    elapsed = sum(float(row["elapsed_seconds"]) for row in rows)
    requests = sum(int(row["expansion_requests"]) for row in rows)
    route_lengths = [int(row["reaction_count"]) for row in rows if row["success"]]
    terminations = Counter(str(row["termination"]) for row in rows)
    metric_keys = (
        "filtered_cache_hits",
        "legacy_raw_cache_hits",
        "raw_branch_candidates",
        "rejected_branch_candidates",
    )
    result = {
        "schema": "dgta-phase36-integrity-confirmatory500-combined-v1",
        "claim_policy": CLAIM_POLICY,
        "sources": {
            "targets": {"path": str(args.targets), "sha256": sha256_file(args.targets)},
            "shards": source_hashes,
        },
        "configuration": reference_config,
        "results": {
            "records": len(rows),
            "heavy_element_conserved_stock_connected_routes": successes,
            "success_rate": successes / len(rows),
            "wilson_95ci": wilson(successes, len(rows)),
            "elapsed_seconds": {
                "total": elapsed,
                "mean_per_target": elapsed / len(rows),
            },
            "logical_requests": {
                "total": requests,
                "mean_per_target": requests / len(rows),
            },
            "mean_reactions_success": (
                sum(route_lengths) / len(route_lengths) if route_lengths else None
            ),
            "integrity_filter_totals": {
                key: sum(
                    int(row["integrity_filter_metrics"].get(key, 0)) for row in rows
                )
                for key in metric_keys
            },
            "terminations": dict(sorted(terminations.items())),
        },
        "targets": rows,
        "interpretation": (
            "Every selected route action passed a necessary heavy-element atom-source "
            "condition. Passing does not prove chemical feasibility. This is a "
            "transparent integrity-corrected reevaluation of the fixed 500-target cohort."
        ),
    }
    atomic_json(args.output, result)
    print(
        json.dumps(
            {key: result[key] for key in ("schema", "sources", "results", "interpretation")},
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
