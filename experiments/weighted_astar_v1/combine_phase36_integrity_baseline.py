#!/usr/bin/env python3
"""Strictly combine Phase-36 integrity-corrected comparator shards."""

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


CLAIMS = {
    "retrostar": "PHASE36_INTEGRITY_CORRECTED_RETROSTAR_CONFIRMATORY500",
    "mcts": "PHASE36_INTEGRITY_CORRECTED_MCTS_CONFIRMATORY500",
    "meea": "PHASE36_INTEGRITY_CORRECTED_MEEA_CONFIRMATORY500",
}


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
    parser.add_argument("--method", choices=tuple(CLAIMS), required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--shard", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_shards <= 0 or len(args.shard) != args.num_shards:
        raise RuntimeError("--shard count must equal --num-shards")
    target_rows = [
        json.loads(line)
        for line in args.targets.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    target_ids = [str(row["target_id"]) for row in target_rows]
    if len(target_ids) != 500 or len(set(target_ids)) != 500:
        raise RuntimeError("Expected exactly 500 unique frozen target IDs")

    expected_schema = f"dgta-phase36-integrity-{args.method}-summary-v1"
    expected_claim = CLAIMS[args.method]
    ignored_config = {"selected_target_ids", "max_targets", "shard_index", "run_fingerprint"}
    reference_config = None
    by_id: dict[str, dict[str, Any]] = {}
    sources = []
    for shard, path in enumerate(args.shard):
        document = load_json(path)
        if document.get("schema") != expected_schema:
            raise RuntimeError(f"Shard {shard} schema mismatch")
        if document.get("claim_policy") != expected_claim:
            raise RuntimeError(f"Shard {shard} claim mismatch")
        expected_ids = target_ids[shard::args.num_shards]
        observed = [str(row["target_id"]) for row in document["targets"]]
        if observed != expected_ids:
            raise RuntimeError(f"Shard {shard} target order or completeness mismatch")
        config = document["run_config"]
        if config.get("num_shards") != args.num_shards or config.get("shard_index") != shard:
            raise RuntimeError(f"Shard {shard} configuration mismatch")
        comparable = {key: value for key, value in config.items() if key not in ignored_config}
        if reference_config is None:
            reference_config = comparable
        elif comparable != reference_config:
            raise RuntimeError("Comparator configuration differs across shards")
        provenance = document.get("phase36_integrity", {})
        if provenance.get("legacy_raw_cache", {}).get("legacy_actions_reused") is not False:
            raise RuntimeError(f"Shard {shard} lacks no-legacy-action guarantee")
        for row in document["targets"]:
            target_id = str(row["target_id"])
            if target_id in by_id:
                raise RuntimeError(f"Duplicate target result: {target_id}")
            success = bool(row.get("stock_connected", row.get("success", False)))
            requests = int(
                row.get("expansion_requests", row.get("syntheseus_model_calls", 0))
            )
            by_id[target_id] = {
                "target_id": target_id,
                "success": success,
                "requests": requests,
                "elapsed_seconds": float(row["elapsed_seconds"]),
                "reaction_count": row.get("reaction_count"),
                "termination": row.get("termination"),
            }
        sources.append({"path": str(path), "sha256": sha256_file(path)})

    if set(by_id) != set(target_ids):
        raise RuntimeError("Combined targets do not match the frozen cohort")
    rows = [by_id[target_id] for target_id in target_ids]
    successes = sum(row["success"] for row in rows)
    total_requests = sum(row["requests"] for row in rows)
    elapsed = sum(row["elapsed_seconds"] for row in rows)
    route_lengths = [
        int(row["reaction_count"])
        for row in rows
        if row["success"] and row["reaction_count"] is not None
    ]
    terminations = Counter(
        str(row["termination"]) for row in rows if row["termination"] is not None
    )
    result = {
        "schema": "dgta-phase36-integrity-baseline-combined-v1",
        "claim_policy": expected_claim,
        "method": args.method,
        "sources": {
            "targets": {"path": str(args.targets), "sha256": sha256_file(args.targets)},
            "shards": sources,
        },
        "configuration": reference_config,
        "results": {
            "records": len(rows),
            "heavy_element_conserved_stock_connected_routes": successes,
            "success_rate": successes / len(rows),
            "wilson_95ci": wilson(successes, len(rows)),
            "logical_requests": {
                "total": total_requests,
                "mean_per_target": total_requests / len(rows),
                "successes_per_1000": (
                    1000.0 * successes / total_requests if total_requests else None
                ),
            },
            "elapsed_seconds": {
                "total": elapsed,
                "mean_per_target": elapsed / len(rows),
            },
            "mean_reactions_success": (
                sum(route_lengths) / len(route_lengths) if route_lengths else None
            ),
            "terminations": dict(sorted(terminations.items())),
        },
        "targets": rows,
        "interpretation": (
            "Every reported successful route was produced from actions that passed the "
            "same necessary heavy-element atom-source filter used by Phase-36 Weighted A*."
        ),
    }
    atomic_json(args.output, result)
    print(
        json.dumps(
            {key: result[key] for key in ("schema", "method", "sources", "results")},
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
