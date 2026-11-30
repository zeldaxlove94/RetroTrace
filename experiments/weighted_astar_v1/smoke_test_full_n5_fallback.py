#!/usr/bin/env python3
"""CPU-only synthetic regression for the Phase-33 fallback protocol."""

from __future__ import annotations

import json
import tempfile
from argparse import Namespace
from pathlib import Path

import full_n5_fallback_protocol as protocol


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def locked_summary(
    path: Path,
    execution_path: Path,
    stage: int,
    outcomes: dict[str, bool],
) -> None:
    execution = json.loads(execution_path.read_text(encoding="utf-8"))
    rows = []
    for target_id in execution["selected_target_ids"]:
        success = outcomes[target_id]
        rows.append(
            {
                "target_id": target_id,
                "success": success,
                "stock_connected": success,
                "elapsed_seconds": float(stage),
                "reaction_count": stage if success else None,
                "syntheseus_model_calls": stage,
                "requests": stage,
            }
        )
    value = {
        "schema": protocol.LOCKED_SCHEMA,
        "claim_policy": protocol.CLAIM_POLICY,
        "stage": stage,
        "execution_manifest": {
            "path": str(execution_path),
            "sha256": protocol.sha256_file(execution_path),
        },
        "raw_summary": None,
        "counts": {
            "completed": len(rows),
            "search_success": sum(bool(row["success"]) for row in rows),
            "stock_connected_route": sum(bool(row["stock_connected"]) for row in rows),
        },
        "totals": {
            "elapsed_seconds": sum(float(row["elapsed_seconds"]) for row in rows),
            "syntheseus_model_calls": sum(int(row["requests"]) for row in rows),
        },
        "targets": rows,
    }
    protocol.frozen_json(path, value)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    checks: list[str] = []
    # Keep the synthetic tree under the repository so Windows sandbox ACLs do
    # not block atomic os.replace calls across virtualized temp locations.
    with tempfile.TemporaryDirectory(prefix="dgta_phase33_smoke_", dir=repo_root) as temporary:
        root = Path(temporary)
        targets = [
            {
                "target_id": f"paroutes-n5-{index:05d}",
                "product_smiles": "C" * (index + 1),
                "source_index": index,
            }
            for index in range(8)
        ]
        target_path = root / "targets.jsonl"
        write_jsonl(target_path, targets)
        stock_path = root / "stock.txt"
        stock_path.write_text("C\n", encoding="utf-8")
        model_path = root / "model_manifest.json"
        write_json(model_path, {"fingerprint": "synthetic-model-fingerprint"})

        configuration = {
            "algorithm": "AND-state Weighted A*",
            "weight": 1.5,
            "heuristic": "complexity",
            "probability_mode": "branch_balanced",
            "ranking_mode": "generator_score",
            "num_shards": 4,
        }
        full_freeze_path = root / "full_freeze.json"
        write_json(
            full_freeze_path,
            {
                "schema": protocol.FULL_FREEZE_SCHEMA,
                "assets": {
                    "jsonl_targets": {
                        "path": str(target_path),
                        "sha256": protocol.sha256_file(target_path),
                        "records": 8,
                    },
                    "stock": {"path": str(stock_path), "sha256": protocol.sha256_file(stock_path)},
                    "model_manifest": {
                        "path": str(model_path),
                        "sha256": protocol.sha256_file(model_path),
                    },
                },
                "configuration": configuration,
            },
        )
        stage1_rows = [
            {
                "target_id": row["target_id"],
                "success": index % 2 == 0,
                "termination": "success" if index % 2 == 0 else "expansion_limit",
                "elapsed_seconds": 1.0,
                "logical_requests": 1,
                "reaction_count": 1 if index % 2 == 0 else None,
                "shard": index % 4,
            }
            for index, row in enumerate(targets)
        ]
        stage1_per_target = root / "stage1_per_target.jsonl"
        write_jsonl(stage1_per_target, stage1_rows)
        stage1_summary = root / "stage1_summary.json"
        write_json(
            stage1_summary,
            {
                "schema": protocol.STAGE1_SCHEMA,
                "sources": {
                    "targets": {"path": str(target_path), "sha256": protocol.sha256_file(target_path)}
                },
                "configuration": configuration,
                "results": {
                    "records": 8,
                    "stock_connected_routes": 4,
                    "logical_requests": {"total": 8},
                },
            },
        )

        phase = root / "phase33"
        protocol.command_freeze(
            Namespace(
                full_freeze_manifest=full_freeze_path,
                stage1_summary=stage1_summary,
                stage1_per_target=stage1_per_target,
                expected_full_freeze_sha256=protocol.sha256_file(full_freeze_path),
                expected_stage1_summary_sha256=protocol.sha256_file(stage1_summary),
                expected_stage1_per_target_sha256=protocol.sha256_file(stage1_per_target),
                expected_records=8,
                expected_stage1_successes=4,
                expected_failures=4,
                num_shards=4,
                repo_root=repo_root,
                output_dir=phase,
            )
        )
        manifest = phase / "freeze_manifest.json"
        failure_ids = [
            row["target_id"] for row in protocol.common.read_jsonl(phase / "stage1_failure_targets.jsonl")
        ]
        assert failure_ids == ["paroutes-n5-00001", "paroutes-n5-00003", "paroutes-n5-00005", "paroutes-n5-00007"]
        checks.append("freeze_exact_stage1_failures")

        stage2_paths: list[Path] = []
        stage3_paths: list[Path] = []
        stage2_outcomes = {
            "paroutes-n5-00001": True,
            "paroutes-n5-00003": True,
            "paroutes-n5-00005": False,
            "paroutes-n5-00007": False,
        }
        stage3_outcomes = {
            "paroutes-n5-00005": True,
            "paroutes-n5-00007": False,
        }
        for shard in range(4):
            out2 = phase / "retrostar_global" / f"shard_{shard}_of_4"
            input2 = out2 / "input_targets.jsonl"
            execution2 = out2 / "execution_manifest.json"
            protocol.command_prepare(
                Namespace(
                    stage=2,
                    manifest=manifest,
                    shard_index=shard,
                    num_shards=4,
                    source_summary=None,
                    source_execution_manifest=None,
                    repo_root=repo_root,
                    output_targets=input2,
                    output_manifest=execution2,
                )
            )
            locked2 = out2 / "locked_summary.json"
            locked_summary(locked2, execution2, 2, stage2_outcomes)
            stage2_paths.append(locked2)

            out3 = phase / "retrostar_branch_conditional" / f"shard_{shard}_of_4"
            input3 = out3 / "input_targets.jsonl"
            execution3 = out3 / "execution_manifest.json"
            protocol.command_prepare(
                Namespace(
                    stage=3,
                    manifest=manifest,
                    shard_index=shard,
                    num_shards=4,
                    source_summary=locked2,
                    source_execution_manifest=execution2,
                    repo_root=repo_root,
                    output_targets=input3,
                    output_manifest=execution3,
                )
            )
            locked3 = out3 / "locked_summary.json"
            locked_summary(locked3, execution3, 3, stage3_outcomes)
            stage3_paths.append(locked3)

        selected_stage3 = sum(
            len(protocol.common.read_jsonl(phase / "retrostar_branch_conditional" / f"shard_{shard}_of_4" / "input_targets.jsonl"))
            for shard in range(4)
        )
        assert selected_stage3 == 2
        checks.append("stage3_only_stage2_failures")

        output = phase / "summary.json"
        per_target = phase / "per_target.jsonl"
        protocol.command_combine(
            Namespace(
                manifest=manifest,
                stage2_summary=stage2_paths,
                stage3_summary=stage3_paths,
                repo_root=repo_root,
                output=output,
                per_target=per_target,
            )
        )
        summary = json.loads(output.read_text(encoding="utf-8"))
        assert summary["results"]["stock_connected_routes"] == 7
        assert summary["results"]["stage_contributions"] == {
            "stage_1": 4,
            "stage_2": 2,
            "stage_3": 1,
            "unresolved": 1,
        }
        assert summary["results"]["stage_inputs"] == {"stage_1": 8, "stage_2": 4, "stage_3": 2}
        assert summary["results"]["logical_requests"]["total"] == 22
        assert len(protocol.common.read_jsonl(per_target)) == 8
        checks.extend(["full_coverage_reconstruction", "stage_request_accounting", "frozen_outputs"])

    print({"status": "PASS", "checks": checks})


if __name__ == "__main__":
    main()

