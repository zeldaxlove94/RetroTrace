#!/usr/bin/env python3
"""CPU-only end-to-end regression for the Phase-39 fallback protocol."""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import phase39_integrity_full_n5_fallback_protocol as protocol


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def wrapper_contract(repo: Path) -> None:
    wrapper = repo / "experiments/weighted_astar_v1/run_phase39_integrity_fallback_wrapper.py"
    tree = ast.parse(wrapper.read_text(encoding="utf-8"))
    constants = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                constants[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception:
                pass
    assert constants["RUNNER_SHA256"] == protocol.RUNNER_SHA256
    assert constants["CLAIM_POLICY"] == protocol.CLAIM_POLICY
    runner = repo / "experiments/weighted_astar_v1/run_syntheseus_retrostar_pilot.py"
    assert protocol.sha256_file(runner) == protocol.RUNNER_SHA256


def raw_summary(execution: dict, manifest: dict, stage: int, successful_ids: set[str]) -> dict:
    frozen = execution["frozen_config"]
    rows = []
    for position, target_id in enumerate(execution["selected_target_ids"]):
        success = target_id in successful_ids
        rows.append(
            {
                "target_id": target_id,
                "success": success,
                "stock_connected": success,
                "elapsed_seconds": float(position + 1),
                "reaction_count": 2 if success else None,
                "syntheseus_model_calls": 10 + position,
            }
        )
    return {
        "schema": f"dgta-phase39-integrity-fallback-stage{stage}-summary-v1",
        "claim_policy": protocol.CLAIM_POLICY,
        "run_config": {
            "algorithm": frozen["algorithm"],
            "value_function": frozen["value_function"],
            "reaction_cost": frozen["reaction_cost"],
            "stop_condition": frozen["stop_condition"],
            "model_call_limit": frozen["model_call_limit"],
            "time_limit_seconds": frozen["time_limit_seconds"],
            "branch_mode": frozen["branch_mode"],
            "probability_mode": frozen["probability_mode"],
            "ranking_mode": frozen["ranking_mode"],
            "seed": frozen["seed"],
            "targets_sha256": execution["input_targets"]["sha256"],
            "stock_sha256": manifest["assets"]["stock"]["sha256"],
            "manifest_fingerprint": manifest["assets"]["model_manifest"]["fingerprint"],
            "cache_namespace": frozen["filtered_cache_namespace"],
            "cache_policy": protocol.CACHE_POLICY,
            "claim_policy": protocol.CLAIM_POLICY,
            "runner_sha256": protocol.RUNNER_SHA256,
            "selected_target_ids": execution["selected_target_ids"],
        },
        "counts": {
            "completed": len(rows),
            "search_success": sum(row["success"] for row in rows),
            "stock_connected_route": sum(row["stock_connected"] for row in rows),
            "targets_over_request_limit": 0,
        },
        "rates": {},
        "means": {},
        "totals": {
            "elapsed_seconds": sum(row["elapsed_seconds"] for row in rows),
            "syntheseus_model_calls": sum(row["syntheseus_model_calls"] for row in rows),
        },
        "targets": rows,
        "phase39_integrity": {
            "stage": stage,
            "filter": protocol.INTEGRITY_FILTER,
            "cache_namespace": frozen["filtered_cache_namespace"],
            "legacy_raw_cache": {
                "path": manifest["legacy_raw_cache"][f"stage_{stage}"]["output_root"],
                "namespace": frozen["legacy_cache_namespace"],
                "legacy_actions_reused": False,
            },
        },
    }


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    wrapper_contract(repo)
    with tempfile.TemporaryDirectory(prefix="phase39-smoke-", dir=repo) as temporary:
        root = Path(temporary)
        targets = [
            {"target_id": f"target-{index:02d}", "product_smiles": "CC", "source_index": index}
            for index in range(24)
        ]
        targets_path = root / "targets.jsonl"
        write_jsonl(targets_path, targets)
        stock = root / "stock.txt"
        stock.write_text("C\n", encoding="utf-8")
        model = root / "model_manifest.json"
        write_json(model, {"fingerprint": "synthetic-model-fingerprint"})
        model_sha = protocol.sha256_file(model)
        stock_sha = protocol.sha256_file(stock)
        target_sha = protocol.sha256_file(targets_path)

        stage1_rows = [
            {
                "target_id": row["target_id"],
                "success": index < 14,
                "termination": "success" if index < 14 else "expansion_limit",
                "elapsed_seconds": 1.0,
                "logical_requests": 5,
                "reaction_count": 1 if index < 14 else None,
                "integrity_filter_metrics": {},
                "shard": index % 12,
            }
            for index, row in enumerate(targets)
        ]
        per_target = root / "stage1_per_target.jsonl"
        write_jsonl(per_target, stage1_rows)
        stage1 = root / "stage1.json"
        write_json(
            stage1,
            {
                "schema": protocol.STAGE1_SCHEMA,
                "claim_policy": protocol.STAGE1_CLAIM,
                "sources": {"targets": {"path": str(targets_path), "sha256": target_sha}},
                "configuration": {
                    "stock_sha256": stock_sha,
                    "model_manifest_sha256": model_sha,
                    "manifest_fingerprint": "synthetic-model-fingerprint",
                },
                "results": {
                    "records": 24,
                    "heavy_element_conserved_stock_connected_routes": 14,
                    "logical_requests": {"total": 120},
                },
            },
        )

        union_manifests = {}
        for stage in (2, 3):
            union_root = root / f"union-stage-{stage}"
            union_root.mkdir()
            namespace = protocol.fallback_config(stage, "synthetic-model-fingerprint")[
                "legacy_cache_namespace"
            ]
            manifest_path = root / f"union-stage-{stage}.json"
            write_json(
                manifest_path,
                {
                    "schema": "dgta-phase39-legacy-raw-cache-union-v1",
                    "stage": stage,
                    "model_manifest": {
                        "path": str(model),
                        "sha256": model_sha,
                        "fingerprint": "synthetic-model-fingerprint",
                    },
                    "legacy_cache_namespace": namespace,
                    "output_root": str(union_root),
                    "unique_json_files": 0,
                    "tree_sha256": "empty-tree",
                },
            )
            union_manifests[stage] = manifest_path

        phase = root / "phase39"
        protocol.command_freeze(
            argparse.Namespace(
                stage1_summary=stage1,
                stage1_per_target=per_target,
                targets=targets_path,
                stock=stock,
                model_manifest=model,
                stage2_union_manifest=union_manifests[2],
                stage3_union_manifest=union_manifests[3],
                expected_stage1_sha256=protocol.sha256_file(stage1),
                expected_stage1_per_target_sha256=protocol.sha256_file(per_target),
                expected_records=24,
                expected_successes=14,
                expected_failures=10,
                num_shards=12,
                repo_root=repo,
                output_dir=phase,
            )
        )
        manifest_path = phase / "freeze_manifest.json"
        manifest = protocol.load_manifest(manifest_path, repo)
        stage2_paths = []
        stage3_paths = []
        for shard in range(12):
            out2 = phase / "stage2" / f"shard-{shard}"
            input2 = out2 / "targets.jsonl"
            execution2 = out2 / "execution.json"
            protocol.command_prepare(
                argparse.Namespace(
                    stage=2,
                    manifest=manifest_path,
                    shard_index=shard,
                    num_shards=12,
                    source_summary=None,
                    source_execution_manifest=None,
                    repo_root=repo,
                    output_targets=input2,
                    output_manifest=execution2,
                )
            )
            execution2_data = protocol.load_json(execution2)
            successes2 = set(execution2_data["selected_target_ids"]) if shard % 3 == 0 else set()
            locked2 = out2 / "locked.json"
            if execution2_data["selected_target_ids"]:
                raw2 = out2 / "raw.json"
                write_json(raw2, raw_summary(execution2_data, manifest, 2, successes2))
                raw2_arg = raw2
            else:
                raw2_arg = None
            protocol.command_finalize(
                argparse.Namespace(
                    manifest=manifest_path,
                    execution_manifest=execution2,
                    raw_summary=raw2_arg,
                    repo_root=repo,
                    output=locked2,
                )
            )
            stage2_paths.append(locked2)

            out3 = phase / "stage3" / f"shard-{shard}"
            input3 = out3 / "targets.jsonl"
            execution3 = out3 / "execution.json"
            protocol.command_prepare(
                argparse.Namespace(
                    stage=3,
                    manifest=manifest_path,
                    shard_index=shard,
                    num_shards=12,
                    source_summary=locked2,
                    source_execution_manifest=execution2,
                    repo_root=repo,
                    output_targets=input3,
                    output_manifest=execution3,
                )
            )
            execution3_data = protocol.load_json(execution3)
            locked3 = out3 / "locked.json"
            if execution3_data["selected_target_ids"]:
                raw3 = out3 / "raw.json"
                write_json(
                    raw3,
                    raw_summary(
                        execution3_data,
                        manifest,
                        3,
                        set(execution3_data["selected_target_ids"]),
                    ),
                )
                raw3_arg = raw3
            else:
                raw3_arg = None
            protocol.command_finalize(
                argparse.Namespace(
                    manifest=manifest_path,
                    execution_manifest=execution3,
                    raw_summary=raw3_arg,
                    repo_root=repo,
                    output=locked3,
                )
            )
            stage3_paths.append(locked3)

        combined = phase / "summary.json"
        combined_targets = phase / "per_target.jsonl"
        protocol.command_combine(
            argparse.Namespace(
                manifest=manifest_path,
                stage2_summary=stage2_paths,
                stage3_summary=stage3_paths,
                repo_root=repo,
                output=combined,
                per_target=combined_targets,
            )
        )
        result = protocol.load_json(combined)
        assert result["results"]["records"] == 24
        assert result["results"]["heavy_element_conserved_stock_connected_routes"] == 24
        assert result["results"]["stage_inputs"]["stage_2"] == 10
        assert len(protocol.read_jsonl(combined_targets)) == 24

        cache_source_a = root / "cache-a"
        cache_source_b = root / "cache-b"
        namespace = protocol.fallback_config(2, "synthetic-model-fingerprint")[
            "legacy_cache_namespace"
        ]
        identical = Path("ab/identical.json")
        metadata_only = Path("cd/metadata.json")
        raw_conflict = Path("ef/conflict.json")
        write_json(cache_source_a / namespace / identical, {"canonical_product": "CC"})
        write_json(cache_source_b / namespace / identical, {"canonical_product": "CC"})
        write_json(
            cache_source_a / namespace / metadata_only,
            {"canonical_product": "CCC", "branch_candidates": {"edit": [], "product": []}, "actions": [1]},
        )
        write_json(
            cache_source_b / namespace / metadata_only,
            {"canonical_product": "CCC", "branch_candidates": {"edit": [], "product": []}, "actions": [2]},
        )
        write_json(
            cache_source_a / namespace / raw_conflict,
            {"canonical_product": "CCCC", "branch_candidates": {"edit": [{"canonical": "C"}], "product": []}},
        )
        write_json(
            cache_source_b / namespace / raw_conflict,
            {"canonical_product": "CCCC", "branch_candidates": {"edit": [{"canonical": "CC"}], "product": []}},
        )
        union_output = root / "union-test"
        union_output_manifest = root / "union-test.json"
        subprocess.run(
            [
                sys.executable,
                str(repo / "experiments/weighted_astar_v1/prepare_phase39_legacy_cache_union.py"),
                "--stage",
                "2",
                "--model-manifest",
                str(model),
                "--source-root",
                str(cache_source_a),
                "--source-root",
                str(cache_source_b),
                "--output-root",
                str(union_output),
                "--output-manifest",
                str(union_output_manifest),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        union_result = protocol.load_json(union_output_manifest)
        assert union_result["unique_json_files"] == 2
        assert union_result["duplicate_identical_entries"] == 1
        assert union_result["duplicate_raw_semantic_equivalent_entries"] == 1
        assert union_result["raw_semantic_conflicts_omitted"] == 1
        assert not (union_output / namespace / raw_conflict).exists()

    print(
        {
            "status": "PASS",
            "checks": [
                "frozen_full_n5_failure_selection",
                "twelve_shard_partition",
                "stage3_only_stage2_failures",
                "integrity_namespace_validation",
                "legacy_actions_not_reused",
                "cascade_reconstruction",
                "legacy_cache_union_deduplication",
                "ambiguous_raw_cache_regeneration",
                "historical_runner_hash",
            ],
        }
    )


if __name__ == "__main__":
    main()
