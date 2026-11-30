#!/usr/bin/env python3
"""Small deterministic protocol and reconstruction test for Phase 20."""

from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory

from simplified_cascade_protocol import (
    MODES,
    PHASE19_COMPARISON_SCHEMA,
    PHASE19_MANIFEST_SCHEMA,
    PHASE19_SUMMARY_SCHEMA,
    cascade_summary,
    command_freeze,
    command_prepare,
    reconstruct,
    sha256_file,
)
import locked1000_reranker_ablation_protocol as common


def test_reconstruction() -> None:
    original = {
        "targets": [
            {"target_id": "a", "stock_connected": True, "expansion_requests": 1},
            {"target_id": "b", "stock_connected": False, "expansion_requests": 100},
            {"target_id": "c", "stock_connected": True, "expansion_requests": 3},
            {"target_id": "d", "stock_connected": False, "expansion_requests": 100},
        ]
    }
    simplified = {
        "targets": [
            {"target_id": "a", "stock_connected": True, "expansion_requests": 2},
            {"target_id": "b", "stock_connected": True, "expansion_requests": 4},
            {"target_id": "c", "stock_connected": False, "expansion_requests": 100},
            {"target_id": "d", "stock_connected": False, "expansion_requests": 100},
        ]
    }
    stage2 = {
        target_id: {"target_id": target_id, "stock_connected": False, "requests": 10}
        for target_id in ("b", "c", "d")
    }
    stage3 = {
        "b": {"target_id": "b", "stock_connected": False, "requests": 20},
        "c": {"target_id": "c", "stock_connected": True, "requests": 20},
        "d": {"target_id": "d", "stock_connected": False, "requests": 20},
    }
    rebuilt = {
        MODES[0]: reconstruct(original, stage2, stage3),
        MODES[1]: reconstruct(simplified, stage2, stage3),
    }
    rows = [
        {
            "target_id": target_id,
            MODES[0]: rebuilt[MODES[0]][target_id],
            MODES[1]: rebuilt[MODES[1]][target_id],
        }
        for target_id in ("a", "b", "c", "d")
    ]
    original_summary = cascade_summary(rows, MODES[0])
    simplified_summary = cascade_summary(rows, MODES[1])
    pairwise = common.pairwise(rows, MODES[1], MODES[0])
    assert original_summary["successes"] == 2
    assert original_summary["expansion_requests"] == 264
    assert simplified_summary["successes"] == 3
    assert simplified_summary["expansion_requests"] == 266
    assert pairwise["counts"] == {
        "both_success": 2,
        "first_only": 1,
        "second_only": 0,
        "neither_success": 1,
    }


def test_freeze_and_sharding() -> None:
    with TemporaryDirectory(dir=Path.cwd()) as temporary:
        root = Path(temporary)
        stock = root / "stock.txt"
        stock.write_text("C\n", encoding="utf-8")
        model = root / "model_manifest.json"
        common.atomic_json(model, {"fingerprint": "synthetic-model"})
        targets = root / "targets.jsonl"
        target_rows = [
            {"target_id": f"t{index:03d}", "product_smiles": "CC", "parent_locked_position": 1000 + index}
            for index in range(500)
        ]
        common.atomic_jsonl(targets, target_rows)
        phase19_manifest = root / "phase19_manifest.json"
        common.atomic_json(
            phase19_manifest,
            {
                "schema": PHASE19_MANIFEST_SCHEMA,
                "assets": {
                    "targets": {"path": str(targets), "sha256": sha256_file(targets)},
                    "stock": {"path": str(stock), "sha256": sha256_file(stock)},
                    "model_manifest": {
                        "path": str(model),
                        "sha256": sha256_file(model),
                        "fingerprint": "synthetic-model",
                    },
                },
                "software": {"code": {}},
            },
        )
        phase19_sha = sha256_file(phase19_manifest)
        original_failures = set(range(130))
        simplified_failures = set(range(74)) | set(range(130, 158))

        def make_summary(mode: str, failures: set[int], path: Path) -> None:
            rows = [
                {
                    "target_id": f"t{index:03d}",
                    "stock_connected": index not in failures,
                    "success": index not in failures,
                    "expansion_requests": 100 if index in failures else 1,
                }
                for index in range(500)
            ]
            common.atomic_json(
                path,
                {
                    "schema": PHASE19_SUMMARY_SCHEMA,
                    "mode": mode,
                    "manifest": {"sha256": phase19_sha},
                    "targets": rows,
                },
            )

        original = root / "original.json"
        simplified = root / "simplified.json"
        make_summary(MODES[0], original_failures, original)
        make_summary(MODES[1], simplified_failures, simplified)
        comparison = root / "comparison.json"
        common.atomic_json(
            comparison,
            {
                "schema": PHASE19_COMPARISON_SCHEMA,
                "records": 500,
                "manifest": {"sha256": phase19_sha},
                "source_hashes": {
                    MODES[0]: sha256_file(original),
                    MODES[1]: sha256_file(simplified),
                },
            },
        )
        output = root / "phase20"
        command_freeze(
            SimpleNamespace(
                phase19_manifest=phase19_manifest,
                phase19_comparison=comparison,
                targets=targets,
                original_summary=original,
                simplified_summary=simplified,
                expected_phase19_manifest_sha256=phase19_sha,
                expected_phase19_comparison_sha256=sha256_file(comparison),
                expected_original_summary_sha256=sha256_file(original),
                expected_simplified_summary_sha256=sha256_file(simplified),
                expected_original_failures=130,
                expected_simplified_failures=102,
                expected_intersection=74,
                expected_union=158,
                repo_root=Path.cwd(),
                output_dir=output,
            )
        )
        frozen = common.load_json(output / "manifest.json")
        assert frozen["selection"]["union_failures"] == 158
        assert len(common.read_jsonl(output / "fallback_union_targets.jsonl")) == 158
        counts = []
        for shard in (0, 1):
            shard_dir = output / f"shard{shard}"
            command_prepare(
                SimpleNamespace(
                    stage=2,
                    manifest=output / "manifest.json",
                    shard_index=shard,
                    num_shards=2,
                    source_summary=None,
                    source_execution_manifest=None,
                    repo_root=Path.cwd(),
                    output_targets=shard_dir / "targets.jsonl",
                    output_manifest=shard_dir / "execution.json",
                )
            )
            counts.append(common.load_json(shard_dir / "execution.json")["input_targets"]["records"])
        assert counts == [79, 79]


def main() -> None:
    test_reconstruction()
    test_freeze_and_sharding()
    print(
        {
            "status": "PASS",
            "checks": [
                "freeze_failure_union",
                "deterministic_two_way_sharding",
                "cascade_reconstruction",
                "logical_request_accounting",
                "paired_counts",
            ],
        }
    )


if __name__ == "__main__":
    main()
