#!/usr/bin/env python3
"""Freeze the Phase-34 ChEMBL-1000 generalization evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-audit", type=Path, required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--search-core", type=Path, required=True)
    parser.add_argument("--expander", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    audit = json.loads(args.asset_audit.read_text(encoding="utf-8"))
    if audit.get("schema") != "dgta-phase34-chembl1000-asset-audit-v1":
        raise RuntimeError("Unsupported Phase-34 asset audit schema")
    training = audit["training_overlap"]
    if training.get("status") != "complete":
        raise RuntimeError("ORD training-product overlap audit is incomplete")
    if not audit["go_no_go"].get("ready_for_search"):
        raise RuntimeError(f"Phase-34 asset gate is closed: {audit['go_no_go']}")

    target_path = Path(audit["outputs"]["targets"]["path"])
    pilot_path = Path(audit["outputs"]["pilot100_targets"]["path"])
    smoke_path = Path(audit["outputs"]["smoke_target"]["path"])
    stock_path = Path(audit["stock"]["path"])
    target_rows = rows(target_path)
    pilot_rows = rows(pilot_path)
    if len(target_rows) != 1000 or len({row["target_id"] for row in target_rows}) != 1000:
        raise RuntimeError("Expected 1,000 unique frozen ChEMBL target IDs")
    if len(pilot_rows) != 100:
        raise RuntimeError("Expected 100 locked pilot targets")

    identity_checks = {
        "targets": (sha256_file(target_path), audit["outputs"]["targets"]["sha256"]),
        "pilot100": (
            sha256_file(pilot_path),
            audit["outputs"]["pilot100_targets"]["sha256"],
        ),
        "smoke": (sha256_file(smoke_path), audit["outputs"]["smoke_target"]["sha256"]),
        "stock": (sha256_file(stock_path), audit["stock"]["sha256"]),
        "training products": (sha256_file(Path(training["path"])), training["sha256"]),
    }
    mismatches = {
        key: {"actual": actual, "expected": expected}
        for key, (actual, expected) in identity_checks.items()
        if actual != expected
    }
    if mismatches:
        raise RuntimeError(f"Phase-34 frozen asset mismatch: {mismatches}")

    overlap_smiles = set(training.get("canonical_target_overlap_smiles", []))
    if len(overlap_smiles) != int(training["canonical_target_overlap"]):
        raise RuntimeError("Training-overlap SMILES list is incomplete")
    overlap_ids = sorted(
        str(row["target_id"])
        for row in target_rows
        if str(row["product_smiles"]) in overlap_smiles
    )
    if len(overlap_ids) != len(overlap_smiles):
        raise RuntimeError("Could not map every training-overlap SMILES to a target ID")

    model_manifest = json.loads(args.model_manifest.read_text(encoding="utf-8"))
    if "fingerprint" not in model_manifest:
        raise RuntimeError("Model manifest does not contain a frozen fingerprint")

    configuration = {
        "algorithm": "AND-state Weighted A*",
        "weight": 1.5,
        "heuristic": "complexity",
        "step_penalty": 0.0,
        "branch_mode": "dual",
        "probability_mode": "branch_balanced",
        "ranking_mode": "generator_score",
        "atom_threshold": 0.85,
        "candidates_per_branch": 5,
        "num_beams": 5,
        "max_input_length": 1024,
        "max_new_tokens": 256,
        "max_expansions": 100,
        "max_expansion_requests": 100,
        "time_limit_seconds": 300.0,
        "seed": 42,
        "full_num_shards": 4,
        "pilot_num_shards": 2,
    }
    manifest = {
        "schema": "dgta-phase34-chembl1000-freeze-v1",
        "claim_policy": "FROZEN_SECOND_BENCHMARK_GENERALIZATION_ONLY",
        "purpose": (
            "Evaluate the unchanged PaRoutes-final DGTA + Weighted A* system on "
            "the published ChEMBL-1000 targets and stock without retuning."
        ),
        "assets": {
            "asset_audit": {
                "path": str(args.asset_audit),
                "sha256": sha256_file(args.asset_audit),
            },
            "targets": {
                "path": str(target_path),
                "sha256": sha256_file(target_path),
                "records": 1000,
            },
            "pilot100_targets": {
                "path": str(pilot_path),
                "sha256": sha256_file(pilot_path),
                "records": 100,
            },
            "smoke_target": {
                "path": str(smoke_path),
                "sha256": sha256_file(smoke_path),
                "target_id": audit["outputs"]["smoke_target"]["target_id"],
            },
            "stock": {
                "path": str(stock_path),
                "sha256": sha256_file(stock_path),
                "records": int(audit["stock"]["records"]),
                "format": "published_csv_raw_canonical",
                "smiles_column": "mol",
            },
            "training_products": {
                "path": training["path"],
                "sha256": training["sha256"],
                "records": int(training["records"]),
            },
            "model_manifest": {
                "path": str(args.model_manifest),
                "sha256": sha256_file(args.model_manifest),
                "fingerprint": model_manifest["fingerprint"],
            },
        },
        "software": {
            "runner": {"path": str(args.runner), "sha256": sha256_file(args.runner)},
            "search_core": {
                "path": str(args.search_core),
                "sha256": sha256_file(args.search_core),
            },
            "expander": {"path": str(args.expander), "sha256": sha256_file(args.expander)},
        },
        "training_overlap": {
            "count": len(overlap_ids),
            "fraction": len(overlap_ids) / 1000.0,
            "target_ids": overlap_ids,
            "policy": (
                "Retain all targets. Report all 1,000 targets, the 999 non-overlap "
                "targets, and the single overlap target separately."
            ),
        },
        "configuration": configuration,
        "execution_order": [
            "engineering_smoke_1",
            "locked_operational_pilot_100",
            "frozen_full_evaluation_1000",
        ],
        "policy": (
            "Pilot and full outcomes cannot change the model, probabilities, ranking, "
            "candidate budget, heuristic, search weight, request limit, or target set."
        ),
    }
    atomic_json(args.output, manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
