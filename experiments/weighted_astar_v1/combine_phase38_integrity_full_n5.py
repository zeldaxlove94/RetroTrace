#!/usr/bin/env python3
"""Strictly combine the 12 frozen Phase-38 PaRoutes n5 Stage-1 shards."""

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
CLAIM_POLICY = "PHASE36_INTEGRITY_CORRECTED_PAROUTES_N5_FINAL"
FREEZE_SCHEMA = "dgta-phase38-integrity-full-n5-freeze-v1"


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
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-target", type=Path, required=True)
    parser.add_argument("--expected-records", type=int, default=10000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    freeze_path = args.root / "freeze_manifest.json"
    freeze = load_json(freeze_path)
    if freeze.get("schema") != FREEZE_SCHEMA:
        raise RuntimeError("Unexpected Phase-38 freeze schema")
    if freeze.get("claim_policy") != CLAIM_POLICY:
        raise RuntimeError("Phase-38 freeze claim policy mismatch")

    targets_path = Path(freeze["assets"]["targets"]["path"])
    expected_target_hash = str(freeze["assets"]["targets"]["sha256"])
    if sha256_file(targets_path) != expected_target_hash:
        raise RuntimeError("Frozen target JSONL hash mismatch")
    target_rows = [
        json.loads(line)
        for line in targets_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    target_ids = [str(row["target_id"]) for row in target_rows]
    if len(target_ids) != args.expected_records or len(set(target_ids)) != args.expected_records:
        raise RuntimeError(f"Expected exactly {args.expected_records} unique target IDs")

    num_shards = int(freeze["configuration"]["num_shards"])
    if num_shards != 12:
        raise RuntimeError("Phase 38 requires exactly 12 shards")
    ignored_config = {"selected_target_ids", "max_targets", "shard_index", "run_fingerprint"}
    reference_config: dict[str, Any] | None = None
    by_id: dict[str, dict[str, Any]] = {}
    sources = []
    for shard in range(num_shards):
        summary_path = (
            args.root
            / "stage1"
            / f"shard_{shard}_of_{num_shards}"
            / "raw_runner"
            / "summary.json"
        )
        document = load_json(summary_path)
        if document.get("schema") != SUMMARY_SCHEMA:
            raise RuntimeError(f"Shard {shard} schema mismatch")
        if document.get("claim_policy") != CLAIM_POLICY:
            raise RuntimeError(f"Shard {shard} claim policy mismatch")
        expected_ids = target_ids[shard::num_shards]
        if int(document["counts"]["completed"]) != len(expected_ids):
            raise RuntimeError(f"Shard {shard} is incomplete")
        observed_ids = [str(row["target_id"]) for row in document["targets"]]
        if observed_ids != expected_ids:
            raise RuntimeError(f"Shard {shard} target order mismatch")

        config = document["run_config"]
        fixed_checks = {
            "claim_policy": CLAIM_POLICY,
            "weight": 1.5,
            "heuristic": "complexity",
            "step_penalty": 0.0,
            "branch_mode": "dual",
            "probability_mode": "branch_balanced",
            "ranking_mode": "generator_score",
            "integrity_mode": "heavy_element_conservation_v1",
            "max_expansions": 100,
            "max_expansion_requests": 100,
            "time_limit_seconds": 300.0,
            "seed": 42,
            "num_shards": num_shards,
            "shard_index": shard,
            "targets_sha256": expected_target_hash,
            "stock_sha256": freeze["assets"]["stock"]["sha256"],
            "model_manifest_sha256": freeze["assets"]["model_manifest"]["sha256"],
        }
        mismatch = {
            key: {"observed": config.get(key), "expected": value}
            for key, value in fixed_checks.items()
            if config.get(key) != value
        }
        expected_legacy = (
            "work/weighted_astar_paroutes_n5/full_n5_final_v1/stage1/"
            f"shard_{shard % 4}_of_4/cache"
        )
        if config.get("legacy_raw_cache", {}).get("path") != expected_legacy:
            mismatch["legacy_raw_cache.path"] = {
                "observed": config.get("legacy_raw_cache", {}).get("path"),
                "expected": expected_legacy,
            }
        if config.get("legacy_raw_cache", {}).get("legacy_actions_reused") is not False:
            mismatch["legacy_actions_reused"] = {"observed": True, "expected": False}
        if mismatch:
            raise RuntimeError(f"Shard {shard} configuration mismatch: {mismatch}")

        comparable = {key: value for key, value in config.items() if key not in ignored_config}
        comparable["legacy_raw_cache"] = {
            key: value
            for key, value in comparable["legacy_raw_cache"].items()
            if key != "path"
        }
        if reference_config is None:
            reference_config = comparable
        elif comparable != reference_config:
            raise RuntimeError("Frozen configurations differ across shards")

        for row in document["targets"]:
            target_id = str(row["target_id"])
            if target_id in by_id:
                raise RuntimeError(f"Duplicate target result: {target_id}")
            by_id[target_id] = {
                "target_id": target_id,
                "success": bool(row["success"]),
                "termination": str(row["termination"]),
                "elapsed_seconds": float(row["elapsed_seconds"]),
                "logical_requests": int(row["expansion_requests"]),
                "reaction_count": row.get("reaction_count"),
                "integrity_filter_metrics": row["integrity_filter_metrics"],
                "shard": shard,
            }
        sources.append({"shard": shard, "path": str(summary_path), "sha256": sha256_file(summary_path)})

    if set(by_id) != set(target_ids):
        raise RuntimeError("Combined target set does not match frozen targets")
    ordered = [by_id[target_id] for target_id in target_ids]
    successes = [row for row in ordered if row["success"]]
    requests = sum(int(row["logical_requests"]) for row in ordered)
    elapsed = sum(float(row["elapsed_seconds"]) for row in ordered)
    route_lengths = [int(row["reaction_count"]) for row in successes]
    terminations = Counter(str(row["termination"]) for row in ordered)
    metric_keys = (
        "filtered_cache_hits",
        "legacy_raw_cache_hits",
        "raw_branch_candidates",
        "rejected_branch_candidates",
    )
    output = {
        "schema": "dgta-phase38-integrity-full-n5-stage1-summary-v1",
        "claim_policy": CLAIM_POLICY,
        "manifest": {"path": str(freeze_path), "sha256": sha256_file(freeze_path)},
        "sources": {"targets": {"path": str(targets_path), "sha256": expected_target_hash}, "shards": sources},
        "configuration": reference_config,
        "results": {
            "records": len(ordered),
            "heavy_element_conserved_stock_connected_routes": len(successes),
            "success_rate": len(successes) / len(ordered),
            "wilson_95ci": wilson(len(successes), len(ordered)),
            "logical_requests": {
                "total": requests,
                "mean_per_target": requests / len(ordered),
                "successes_per_1000": len(successes) / requests * 1000.0,
            },
            "elapsed_seconds": {
                "total_gpu_seconds": elapsed,
                "mean_per_target": elapsed / len(ordered),
            },
            "mean_reactions_success": sum(route_lengths) / len(route_lengths) if route_lengths else None,
            "integrity_filter_totals": {
                key: sum(int(row["integrity_filter_metrics"].get(key, 0)) for row in ordered)
                for key in metric_keys
            },
            "terminations": dict(sorted(terminations.items())),
        },
        "next_stage": "Freeze only these Stage-1 failures before launching the fixed Phase-37 fallback policy.",
        "interpretation": (
            "Every selected route action passed a necessary heavy-element atom-source condition. "
            "Passing does not prove chemical feasibility. Parameters were frozen before this run."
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
