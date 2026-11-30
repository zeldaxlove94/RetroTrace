#!/usr/bin/env python3
"""CPU-only regression test for Phase-36 baseline combining and pairing."""

from __future__ import annotations

import ast
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import combine_phase36_integrity_baseline as combine
import compare_phase36_integrity_searches as compare


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_wrapper_contract() -> None:
    directory = Path(__file__).resolve().parent
    wrapper = directory / "run_integrity_search_wrapper.py"
    tree = ast.parse(wrapper.read_text(encoding="utf-8"))
    methods = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "METHODS"
            for target in node.targets
        ):
            methods = ast.literal_eval(node.value)
            break
    assert methods is not None
    assert set(methods) == {"retrostar", "mcts", "meea"}
    for method, specification in methods.items():
        runner = directory / f"{specification['module']}.py"
        assert runner.is_file(), (method, runner)
        assert sha256_file(runner) == specification["runner_sha256"], method
        assert specification["claim"].startswith("PHASE36_INTEGRITY_CORRECTED_")


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def run_main(main, arguments: list[str]) -> None:
    previous = sys.argv
    try:
        sys.argv = ["smoke", *arguments]
        main()
    finally:
        sys.argv = previous


def baseline_success(method: str, position: int) -> bool:
    divisors = {"retrostar": 3, "mcts": 4, "meea": 5}
    return position % divisors[method] != 0


def main() -> None:
    check_wrapper_contract()
    with tempfile.TemporaryDirectory(
        prefix="phase36-baseline-smoke-", dir=Path.cwd()
    ) as directory:
        root = Path(directory)
        targets = root / "targets.jsonl"
        target_rows = [
            {"target_id": f"target-{position:04d}", "smiles": "CC"}
            for position in range(500)
        ]
        targets.write_text(
            "".join(json.dumps(row) + "\n" for row in target_rows),
            encoding="utf-8",
        )

        combined_paths: dict[str, Path] = {}
        for method, claim in combine.CLAIMS.items():
            shard_paths = []
            for shard in range(6):
                selected = list(enumerate(target_rows))[shard::6]
                rows = []
                for position, target in selected:
                    success = baseline_success(method, position)
                    rows.append(
                        {
                            "target_id": target["target_id"],
                            "success": success,
                            "stock_connected": success,
                            "elapsed_seconds": float(position + 1) / 10.0,
                            (
                                "expansion_requests"
                                if method == "meea"
                                else "syntheseus_model_calls"
                            ): position % 100 + 1,
                            "reaction_count": position % 6 + 1 if success else None,
                            "termination": "success" if success else "limit",
                        }
                    )
                config = {
                    "algorithm": method,
                    "selected_target_ids": [row["target_id"] for row in rows],
                    "max_targets": len(rows),
                    "num_shards": 6,
                    "shard_index": shard,
                    "run_fingerprint": f"fingerprint-{shard}",
                    "cache_namespace": "shared-filtered-namespace",
                }
                document = {
                    "schema": f"dgta-phase36-integrity-{method}-summary-v1",
                    "claim_policy": claim,
                    "run_config": config,
                    "targets": rows,
                    "phase36_integrity": {
                        "legacy_raw_cache": {"legacy_actions_reused": False}
                    },
                }
                path = root / method / f"shard-{shard}.json"
                write_json(path, document)
                shard_paths.append(path)

            output = root / method / "summary.json"
            arguments = [
                "--method",
                method,
                "--targets",
                str(targets),
                "--num-shards",
                "6",
            ]
            for path in shard_paths:
                arguments.extend(["--shard", str(path)])
            arguments.extend(["--output", str(output)])
            run_main(combine.main, arguments)
            combined = json.loads(output.read_text(encoding="utf-8"))
            expected = sum(baseline_success(method, position) for position in range(500))
            assert combined["results"][
                "heavy_element_conserved_stock_connected_routes"
            ] == expected
            assert [row["target_id"] for row in combined["targets"]] == [
                row["target_id"] for row in target_rows
            ]
            combined_paths[method] = output

        weighted_rows = [
            {
                "target_id": row["target_id"],
                "success": position % 2 == 0,
                "expansion_requests": position % 100 + 1,
            }
            for position, row in enumerate(target_rows)
        ]
        weighted_successes = sum(row["success"] for row in weighted_rows)
        weighted = root / "weighted.json"
        write_json(
            weighted,
            {
                "schema": "dgta-phase36-integrity-confirmatory500-combined-v1",
                "results": {
                    "heavy_element_conserved_stock_connected_routes": weighted_successes,
                    "logical_requests": {
                        "total": sum(row["expansion_requests"] for row in weighted_rows)
                    },
                },
                "targets": weighted_rows,
            },
        )
        paired = root / "paired.json"
        run_main(
            compare.main,
            [
                "--weighted",
                str(weighted),
                "--retrostar",
                str(combined_paths["retrostar"]),
                "--mcts",
                str(combined_paths["mcts"]),
                "--meea",
                str(combined_paths["meea"]),
                "--output",
                str(paired),
            ],
        )
        comparison = json.loads(paired.read_text(encoding="utf-8"))
        assert comparison["records"] == 500
        assert set(comparison["pairwise"]) == {
            "weighted_vs_retrostar",
            "weighted_vs_mcts",
            "weighted_vs_meea",
        }
        assert compare.exact_mcnemar(0, 0) == 1.0
        assert compare.exact_mcnemar(10, 0) == 0.001953125

    print(
        {
            "status": "PASS",
            "checks": [
                "six_shard_strict_combine",
                "frozen_target_order",
                "method_specific_request_fields",
                "paired_target_alignment",
                "exact_mcnemar",
                "wrapper_method_claim_mapping",
                "historical_runner_frozen_hashes",
            ],
        }
    )


if __name__ == "__main__":
    main()
