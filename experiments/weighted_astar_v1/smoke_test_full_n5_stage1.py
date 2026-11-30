#!/usr/bin/env python3
"""Synthetic end-to-end regression for the Phase-32 strict combiner."""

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
    smoke_root = HERE.parents[1] / "tmp"
    smoke_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=smoke_root) as temporary:
        root = Path(temporary) / "full"
        targets = root / "targets.jsonl"
        rows = [
            {"target_id": f"paroutes-n5-{index:05d}", "product_smiles": "CC", "source_index": index}
            for index in range(8)
        ]
        targets.parent.mkdir(parents=True)
        targets.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        configuration = {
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
        }
        write_json(
            root / "freeze_manifest.json",
            {
                "schema": "dgta-paroutes-n5-full-final-freeze-v1",
                "assets": {
                    "jsonl_targets": {"sha256": sha(targets)},
                    "stock": {"sha256": "stock-hash"},
                },
                "configuration": configuration,
            },
        )
        for shard in range(4):
            selected = rows[shard::4]
            target_results = []
            for position, row in enumerate(selected):
                success = position == 0
                target_results.append(
                    {
                        "target_id": row["target_id"],
                        "success": success,
                        "stock_connected": success,
                        "termination": "success" if success else "expansion_limit",
                        "elapsed_seconds": 10.0 + shard,
                        "expansion_requests": 20 + position,
                        "reaction_count": 2 if success else None,
                    }
                )
            run_config = {
                "claim_policy": "STANDARD_PAROUTES_N5_FINAL_EVALUATION",
                **{key: configuration[key] for key in (
                    "weight", "heuristic", "step_penalty", "branch_mode",
                    "probability_mode", "ranking_mode", "max_expansions",
                    "max_expansion_requests", "time_limit_seconds", "seed"
                )},
                "num_shards": 4,
                "shard_index": shard,
                "targets_sha256": sha(targets),
                "stock_sha256": "stock-hash",
            }
            write_json(
                root / "stage1" / f"shard_{shard}_of_4" / "raw_runner" / "summary.json",
                {
                    "schema": "dgta-weighted-astar-pilot-summary-v1",
                    "run_config": run_config,
                    "counts": {"completed": len(target_results)},
                    "targets": target_results,
                },
            )
        output = root / "stage1_summary.json"
        per_target = root / "stage1_per_target.jsonl"
        subprocess.run(
            [
                sys.executable,
                str(HERE / "combine_full_n5_stage1.py"),
                "--root",
                str(root),
                "--output",
                str(output),
                "--per-target",
                str(per_target),
                "--expected-records",
                "8",
                "--expected-shard-records",
                "2",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        result = json.loads(output.read_text(encoding="utf-8"))
        assert result["results"]["records"] == 8
        assert result["results"]["stock_connected_routes"] == 4
        assert result["results"]["terminations"] == {"expansion_limit": 4, "success": 4}
        assert len(per_target.read_text(encoding="utf-8").splitlines()) == 8
    print({"status": "PASS", "checks": ["four_shard_validation", "target_coverage", "strict_config", "aggregate_metrics"]})


if __name__ == "__main__":
    main()
