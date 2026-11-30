#!/usr/bin/env python3
"""Freeze the integrity-corrected PaRoutes n5 10,000-target Stage-1 run."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


EXPECTED_TARGETS_SHA256 = "fb9dc55c755191b7e8360b61907f6112fd72a3c6b5f5472e473b6b915fd48c76"
EXPECTED_STOCK_SHA256 = "199ec2d9fad0638c3ae53f2ea091dcd6bf9207a938b12ae1aa9429c37dd097af"
EXPECTED_MODEL_MANIFEST_SHA256 = "071a69cd71bf932db9ca51e696e60de1c5ff01669e21f57dd4ff9dce164b0d9d"
EXPECTED_LEGACY_SHARD_HASHES = (
    "11048cf3c1473c9e212ba486d11504634eceb543b7832af4fadcf3a58cd1c173",
    "568dbe3bcd2ac40e49cd871887b25ce6fe378287376e52227a12ceca6bf19637",
    "ae55daa76fbc5c1fb5dc847821e28a125c15d17ec1f5984b9b395a518f6c099c",
    "8c068c4f5b579dc419d07cebd9cd41f8012c4ecded28fb51167a6c42698beac5",
)
CLAIM_POLICY = "PHASE36_INTEGRITY_CORRECTED_PAROUTES_N5_FINAL"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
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


def require_hash(path: Path, expected: str, label: str) -> None:
    observed = sha256_file(path)
    if observed != expected:
        raise RuntimeError(f"{label} SHA256 mismatch: {observed} != {expected}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-root", type=Path, required=True)
    parser.add_argument("--stock", type=Path, required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_shards != 12:
        raise RuntimeError("Phase 38 is frozen to exactly 12 shards")

    targets = args.full_root / "targets.jsonl"
    require_hash(targets, EXPECTED_TARGETS_SHA256, "PaRoutes n5 JSONL targets")
    require_hash(args.stock, EXPECTED_STOCK_SHA256, "PaRoutes n5 stock")
    require_hash(args.model_manifest, EXPECTED_MODEL_MANIFEST_SHA256, "model manifest")
    target_rows = [
        json.loads(line)
        for line in targets.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    target_ids = [str(row["target_id"]) for row in target_rows]
    if len(target_ids) != 10000 or len(set(target_ids)) != 10000:
        raise RuntimeError("Expected exactly 10,000 unique frozen PaRoutes n5 targets")

    legacy_sources = []
    cache_mapping = []
    for legacy_shard, expected_hash in enumerate(EXPECTED_LEGACY_SHARD_HASHES):
        summary = (
            args.full_root
            / "stage1"
            / f"shard_{legacy_shard}_of_4"
            / "raw_runner"
            / "summary.json"
        )
        cache = args.full_root / "stage1" / f"shard_{legacy_shard}_of_4" / "cache"
        require_hash(summary, expected_hash, f"legacy Stage-1 shard {legacy_shard}")
        if not cache.is_dir():
            raise RuntimeError(f"Missing legacy raw cache: {cache}")
        legacy_sources.append(
            {
                "shard": legacy_shard,
                "summary": {"path": str(summary), "sha256": expected_hash},
                "cache": str(cache),
                "reuse_scope": "raw_branch_candidates_only",
                "legacy_actions_reused": False,
            }
        )
    for shard in range(args.num_shards):
        cache_mapping.append(
            {
                "phase38_shard": shard,
                "legacy_phase32_shard": shard % 4,
                "reason": "12-shard modulo partition is nested within the frozen 4-shard partition",
            }
        )

    code_dir = Path(__file__).resolve().parent
    code_names = (
        "prepare_phase38_integrity_full_n5.py",
        "run_integrity_weighted_astar_pilot.py",
        "integrity_expander.py",
        "single_step_expander.py",
        "weighted_astar.py",
        "ranking_policies.py",
        "combine_phase38_integrity_full_n5.py",
    )
    software = {
        name: {"path": str(code_dir / name), "sha256": sha256_file(code_dir / name)}
        for name in code_names
    }
    manifest = {
        "schema": "dgta-phase38-integrity-full-n5-freeze-v1",
        "claim_policy": CLAIM_POLICY,
        "purpose": (
            "Frozen integrity-corrected Weighted A* Stage-1 evaluation on all "
            "10,000 PaRoutes n5 targets, without parameter tuning."
        ),
        "assets": {
            "targets": {
                "path": str(targets),
                "sha256": EXPECTED_TARGETS_SHA256,
                "records": 10000,
            },
            "stock": {"path": str(args.stock), "sha256": EXPECTED_STOCK_SHA256},
            "model_manifest": {
                "path": str(args.model_manifest),
                "sha256": EXPECTED_MODEL_MANIFEST_SHA256,
            },
        },
        "legacy_raw_cache": {
            "sources": legacy_sources,
            "mapping": cache_mapping,
            "policy": (
                "Legacy cache entries may supply only frozen raw branch candidates. "
                "Every action is rebuilt after the heavy-element filter."
            ),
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
            "num_shards": args.num_shards,
            "integrity_filter": {
                "name": "heavy_element_conservation",
                "version": 1,
                "rule": (
                    "For every non-hydrogen element, the summed precursor atom count "
                    "must be at least the product atom count."
                ),
                "interpretation": (
                    "Necessary atom-source condition only; passing does not establish "
                    "reaction feasibility or experimental validity."
                ),
            },
        },
        "software": software,
        "analysis": {
            "primary": "integrity-corrected stock-connected route coverage on PaRoutes n5",
            "policy": (
                "No tuning or model selection is permitted from this run. The two-stage "
                "fallback may start only after Stage 1 is complete and frozen."
            ),
        },
    }
    output = args.output_dir / "freeze_manifest.json"
    atomic_json(output, manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
