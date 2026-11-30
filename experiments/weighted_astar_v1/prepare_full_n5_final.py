#!/usr/bin/env python3
"""Freeze the full 10,000-target PaRoutes n5 final-system evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


TARGETS_SHA256 = "dd5d37e63ec05c3d72fee14607e4bd90d0ccc4eedf38129cd69dab3e5bdb0e56"
STOCK_SHA256 = "199ec2d9fad0638c3ae53f2ea091dcd6bf9207a938b12ae1aa9429c37dd097af"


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


def atomic_json(path: Path, value: Any) -> None:
    atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--stock", type=Path, required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--search-core", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target_sha = sha256_file(args.targets)
    stock_sha = sha256_file(args.stock)
    if target_sha != TARGETS_SHA256:
        raise RuntimeError(f"Unexpected PaRoutes n5 targets hash: {target_sha}")
    if stock_sha != STOCK_SHA256:
        raise RuntimeError(f"Unexpected PaRoutes n5 stock hash: {stock_sha}")
    smiles = [line.strip() for line in args.targets.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(smiles) != 10000 or len(set(smiles)) != 10000:
        raise RuntimeError("Expected 10,000 unique raw PaRoutes n5 targets")
    rows = [
        {
            "target_id": f"paroutes-n5-{index:05d}",
            "product_smiles": value,
            "source_index": index,
        }
        for index, value in enumerate(smiles)
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_targets = args.output_dir / "targets.jsonl"
    atomic_text(
        output_targets,
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
    )
    manifest = {
        "schema": "dgta-paroutes-n5-full-final-freeze-v1",
        "claim_policy": "STANDARD_PAROUTES_N5_FINAL_EVALUATION",
        "purpose": "Final frozen Stage-1 evaluation on all 10,000 PaRoutes n5 targets.",
        "assets": {
            "raw_targets": {"path": str(args.targets), "sha256": target_sha, "records": 10000},
            "jsonl_targets": {
                "path": str(output_targets),
                "sha256": sha256_file(output_targets),
                "records": 10000,
            },
            "stock": {"path": str(args.stock), "sha256": stock_sha},
            "model_manifest": {
                "path": str(args.model_manifest),
                "sha256": sha256_file(args.model_manifest),
            },
        },
        "software": {
            "runner": {"path": str(args.runner), "sha256": sha256_file(args.runner)},
            "search_core": {"path": str(args.search_core), "sha256": sha256_file(args.search_core)},
        },
        "configuration": {
            "algorithm": "AND-state Weighted A*",
            "weight": 1.5,
            "heuristic": "complexity",
            "step_penalty": 0.0,
            "branch_mode": "dual",
            "probability_mode": "branch_balanced",
            "ranking_mode": "generator_score",
            "candidates_per_branch": 5,
            "num_beams": 5,
            "max_expansions": 100,
            "max_expansion_requests": 100,
            "time_limit_seconds": 300.0,
            "seed": 42,
            "num_shards": 4,
        },
        "policy": (
            "No tuning or model selection is permitted from this evaluation. "
            "Fallback is run only after Stage 1 is frozen and summarized."
        ),
    }
    atomic_json(args.output_dir / "freeze_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
