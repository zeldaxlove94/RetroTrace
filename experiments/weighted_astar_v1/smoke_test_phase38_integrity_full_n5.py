#!/usr/bin/env python3
"""Synthetic regression test for the strict Phase-38 12-shard combiner."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path


HERE = Path(__file__).resolve().parent


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def main() -> None:
    smoke_parent = HERE.parents[1] / "tmp"
    smoke_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=smoke_parent) as temporary:
        root = Path(temporary) / "phase38"
        targets = root / "targets.jsonl"
        rows = [
            {
                "target_id": f"paroutes-n5-{index:05d}",
                "product_smiles": "CC",
                "source_index": index,
            }
            for index in range(24)
        ]
        targets.parent.mkdir(parents=True)
        targets.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        write_json(
            root / "freeze_manifest.json",
            {
                "schema": "dgta-phase38-integrity-full-n5-freeze-v1",
                "claim_policy": "PHASE36_INTEGRITY_CORRECTED_PAROUTES_N5_FINAL",
                "assets": {
                    "targets": {"path": str(targets), "sha256": sha(targets), "records": 24},
                    "stock": {"sha256": "stock-hash"},
                    "model_manifest": {"sha256": "model-hash"},
                },
                "configuration": {"num_shards": 12},
            },
        )

        for shard in range(12):
            selected = rows[shard::12]
            target_results = []
            for position, row in enumerate(selected):
                success = position == 0
                target_results.append(
                    {
                        "target_id": row["target_id"],
                        "success": success,
                        "termination": "success" if success else "expansion_limit",
                        "elapsed_seconds": 1.0 + shard,
                        "expansion_requests": 5 + position,
                        "reaction_count": 2 if success else None,
                        "integrity_filter_metrics": {
                            "filtered_cache_hits": 0,
                            "legacy_raw_cache_hits": 1,
                            "raw_branch_candidates": 10,
                            "rejected_branch_candidates": 2,
                        },
                    }
                )
            run_config = {
                "claim_policy": "PHASE36_INTEGRITY_CORRECTED_PAROUTES_N5_FINAL",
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
                "num_shards": 12,
                "shard_index": shard,
                "targets_sha256": sha(targets),
                "stock_sha256": "stock-hash",
                "model_manifest_sha256": "model-hash",
                "selected_target_ids": [row["target_id"] for row in selected],
                "max_targets": len(selected),
                "run_fingerprint": f"fingerprint-{shard}",
                "cache_namespace": "filtered-namespace",
                "legacy_raw_cache": {
                    "path": (
                        "work/weighted_astar_paroutes_n5/full_n5_final_v1/stage1/"
                        f"shard_{shard % 4}_of_4/cache"
                    ),
                    "namespace": "legacy-namespace",
                    "reuse_scope": "raw_branch_candidates_only",
                    "legacy_actions_reused": False,
                },
                "software": {"runner.py": "runner-hash"},
            }
            write_json(
                root / "stage1" / f"shard_{shard}_of_12" / "raw_runner" / "summary.json",
                {
                    "schema": "dgta-phase36-integrity-weighted-astar-summary-v1",
                    "claim_policy": "PHASE36_INTEGRITY_CORRECTED_PAROUTES_N5_FINAL",
                    "run_config": run_config,
                    "counts": {"completed": len(target_results)},
                    "targets": target_results,
                },
            )

        output = root / "summary.json"
        per_target = root / "per_target.jsonl"
        command = [
            sys.executable,
            str(HERE / "combine_phase38_integrity_full_n5.py"),
            "--root",
            str(root),
            "--output",
            str(output),
            "--per-target",
            str(per_target),
            "--expected-records",
            "24",
        ]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        result = json.loads(output.read_text(encoding="utf-8"))
        assert result["results"]["records"] == 24
        assert result["results"]["heavy_element_conserved_stock_connected_routes"] == 12
        assert len(per_target.read_text(encoding="utf-8").splitlines()) == 24

        shard_zero = root / "stage1" / "shard_0_of_12" / "raw_runner" / "summary.json"
        tampered = json.loads(shard_zero.read_text(encoding="utf-8"))
        tampered["targets"].reverse()
        write_json(shard_zero, tampered)
        failed = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert failed.returncode != 0

    print(
        {
            "status": "PASS",
            "checks": [
                "twelve_shard_reconstruction",
                "strict_target_order",
                "frozen_config_equivalence",
                "legacy_cache_mapping",
                "integrity_metrics",
            ],
        }
    )


if __name__ == "__main__":
    main()
