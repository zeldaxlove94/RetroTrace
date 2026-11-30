#!/usr/bin/env python3
"""Synthetic end-to-end regression for the Phase-31 timing analyzer."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path


HERE = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def config(method: str) -> dict:
    value = {
        "seed": 42,
        "branch_mode": "dual",
        "probability_mode": "branch_balanced",
        "ranking_mode": "generator_score",
        "time_limit_seconds": 300.0,
    }
    if method == "weighted":
        value.update(weight=1.5, heuristic="complexity", max_expansion_requests=100)
    elif method == "meea":
        value.update(
            simulations=100,
            cpuct=4.0,
            heuristic="complexity",
            max_expansion_requests=100,
        )
    else:
        value.update(model_call_limit=100, stop_on_first_solution=True)
    return value


def main() -> None:
    smoke_root = HERE.parents[1] / "tmp"
    smoke_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=smoke_root) as temporary:
        temporary_root = Path(temporary)
        source = temporary_root / "source500.jsonl"
        source.write_text(
            "".join(
                json.dumps(
                    {"target_id": f"source-{index}", "product_smiles": f"C{'C' * (index % 5)}"}
                )
                + "\n"
                for index in range(500)
            ),
            encoding="utf-8",
        )
        prepared = temporary_root / "prepared"
        subprocess.run(
            [
                sys.executable,
                str(HERE / "prepare_confirm100_cold_timing.py"),
                "--source",
                str(source),
                "--output-dir",
                str(prepared),
                "--expected-source-sha256",
                sha256(source),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        prepared_manifest = json.loads(
            (prepared / "freeze_manifest.json").read_text(encoding="utf-8")
        )
        assert prepared_manifest["selection"]["records"] == 100
        assert [item["records"] for item in prepared_manifest["output"]["shards"]] == [50, 50]

        root = temporary_root / "timing"
        rows = [
            {"target_id": f"target-{index}", "product_smiles": "CC"}
            for index in range(4)
        ]
        targets = root / "targets.jsonl"
        targets.parent.mkdir(parents=True)
        targets.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        write_json(
            root / "freeze_manifest.json",
            {
                "schema": "dgta-confirm100-cold-timing-freeze-v1",
                "output": {"targets": {"sha256": sha256(targets)}},
            },
        )
        for method in ("weighted", "meea", "mcts"):
            for shard in range(2):
                shard_root = root / method / f"shard_{shard}_of_2"
                write_json(
                    shard_root / "cold_start_marker.json",
                    {"initial_cache_files": 0},
                )
                write_json(
                    shard_root / "invocation_wall_time.json",
                    {"wall_seconds": 20 + shard},
                )
                selected = rows[shard::2]
                target_results = []
                for index, row in enumerate(selected):
                    base = {
                        "target_id": row["target_id"],
                        "success": index == 0 or method != "mcts",
                        "stock_connected": index == 0 or method != "mcts",
                        "elapsed_seconds": float(10 + index + shard),
                    }
                    if method == "mcts":
                        base["syntheseus_model_calls"] = 20 + index
                    else:
                        base["expansion_requests"] = 20 + index
                    target_results.append(base)
                totals = {
                    "elapsed_seconds": sum(row["elapsed_seconds"] for row in target_results)
                }
                if method == "mcts":
                    totals.update(
                        syntheseus_model_calls=sum(
                            row["syntheseus_model_calls"] for row in target_results
                        ),
                        dgta_persistent_cache_hits=0,
                    )
                else:
                    totals.update(
                        expansion_requests=sum(
                            row["expansion_requests"] for row in target_results
                        ),
                        persistent_cache_hits=0,
                    )
                write_json(
                    shard_root / "raw_runner" / "summary.json",
                    {
                        "run_config": config(method),
                        "targets": target_results,
                        "totals": totals,
                    },
                )

        output = root / "summary.json"
        csv_path = root / "per_target.csv"
        subprocess.run(
            [
                sys.executable,
                str(HERE / "analyze_confirm100_cold_timing.py"),
                "--root",
                str(root),
                "--output",
                str(output),
                "--per-target-csv",
                str(csv_path),
                "--expected-records",
                "4",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        result = json.loads(output.read_text(encoding="utf-8"))
        assert result["methods"]["weighted"]["records"] == 4
        assert result["methods"]["mcts"]["successes"] == 2
        assert "weighted_vs_meea" in result["paired_comparisons"]
        assert len(csv_path.read_text(encoding="utf-8").splitlines()) == 5
    print(
        {
            "status": "PASS",
            "checks": [
                "deterministic_confirm100_freeze",
                "cold_marker_validation",
                "three_method_merge",
                "paired_timing_bootstrap",
                "per_target_csv",
            ],
        }
    )


if __name__ == "__main__":
    main()
