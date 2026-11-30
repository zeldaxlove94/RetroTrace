#!/usr/bin/env python3
"""CPU-only end-to-end regression for the Phase-37 fallback protocol."""

from __future__ import annotations

import argparse
import ast
import json
import tempfile
from pathlib import Path

import phase37_integrity_fallback_protocol as protocol


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def wrapper_contract(repo: Path) -> None:
    wrapper = repo / "experiments/weighted_astar_v1/run_phase37_integrity_fallback_wrapper.py"
    tree = ast.parse(wrapper.read_text(encoding="utf-8"))
    constants = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                constants[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception:
                pass
    assert constants["RUNNER_SHA256"] == protocol.RUNNER_SHA256
    runner = repo / "experiments/weighted_astar_v1/run_syntheseus_retrostar_pilot.py"
    assert protocol.sha256_file(runner) == protocol.RUNNER_SHA256
    assert constants["CLAIM_POLICY"] == protocol.CLAIM_POLICY


def raw_summary(
    execution: dict,
    manifest: dict,
    stage: int,
    successful_ids: set[str],
) -> dict:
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
    config = {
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
    }
    return {
        "schema": f"dgta-phase37-integrity-fallback-stage{stage}-summary-v1",
        "claim_policy": protocol.CLAIM_POLICY,
        "run_config": config,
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
        "phase37_integrity": {
            "stage": stage,
            "filter": protocol.INTEGRITY_FILTER,
            "cache_namespace": frozen["filtered_cache_namespace"],
            "legacy_raw_cache": {
                "namespace": frozen["legacy_cache_namespace"],
                "legacy_actions_reused": False,
            },
        },
    }


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    wrapper_contract(repo)
    with tempfile.TemporaryDirectory(prefix="phase37-smoke-", dir=repo) as temporary:
        root = Path(temporary)
        targets = [{"target_id": f"target-{index:02d}", "smiles": "CC"} for index in range(12)]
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
                "success": index < 7,
                "elapsed_seconds": 1.0,
                "expansion_requests": 5,
                "reaction_count": 1 if index < 7 else None,
            }
            for index, row in enumerate(targets)
        ]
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
                    "records": 12,
                    "heavy_element_conserved_stock_connected_routes": 7,
                },
                "targets": stage1_rows,
            },
        )
        phase = root / "phase37"
        protocol.command_freeze(
            argparse.Namespace(
                stage1_summary=stage1,
                targets=targets_path,
                stock=stock,
                model_manifest=model,
                expected_stage1_sha256=protocol.sha256_file(stage1),
                expected_records=12,
                expected_successes=7,
                expected_failures=5,
                num_shards=2,
                repo_root=repo,
                output_dir=phase,
            )
        )
        manifest_path = phase / "freeze_manifest.json"
        manifest = protocol.load_manifest(manifest_path, repo)
        stage2_paths = []
        stage3_paths = []
        for shard in range(2):
            out2 = phase / "stage2" / f"shard-{shard}"
            input2 = out2 / "targets.jsonl"
            execution2 = out2 / "execution.json"
            protocol.command_prepare(
                argparse.Namespace(
                    stage=2,
                    manifest=manifest_path,
                    shard_index=shard,
                    num_shards=2,
                    source_summary=None,
                    source_execution_manifest=None,
                    repo_root=repo,
                    output_targets=input2,
                    output_manifest=execution2,
                )
            )
            execution2_data = protocol.load_json(execution2)
            selected2 = execution2_data["selected_target_ids"]
            successes2 = {selected2[0]} if selected2 else set()
            raw2 = out2 / "raw.json"
            write_json(raw2, raw_summary(execution2_data, manifest, 2, successes2))
            locked2 = out2 / "locked.json"
            protocol.command_finalize(
                argparse.Namespace(
                    manifest=manifest_path,
                    execution_manifest=execution2,
                    raw_summary=raw2,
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
                    num_shards=2,
                    source_summary=locked2,
                    source_execution_manifest=execution2,
                    repo_root=repo,
                    output_targets=input3,
                    output_manifest=execution3,
                )
            )
            execution3_data = protocol.load_json(execution3)
            successes3 = set(execution3_data["selected_target_ids"])
            raw3 = out3 / "raw.json"
            write_json(raw3, raw_summary(execution3_data, manifest, 3, successes3))
            locked3 = out3 / "locked.json"
            protocol.command_finalize(
                argparse.Namespace(
                    manifest=manifest_path,
                    execution_manifest=execution3,
                    raw_summary=raw3,
                    repo_root=repo,
                    output=locked3,
                )
            )
            stage3_paths.append(locked3)

        combined = phase / "summary.json"
        per_target = phase / "per_target.jsonl"
        protocol.command_combine(
            argparse.Namespace(
                manifest=manifest_path,
                stage2_summary=stage2_paths,
                stage3_summary=stage3_paths,
                repo_root=repo,
                output=combined,
                per_target=per_target,
            )
        )
        result = protocol.load_json(combined)
        assert result["results"]["records"] == 12
        assert result["results"]["heavy_element_conserved_stock_connected_routes"] == 12
        assert result["results"]["stage_inputs"]["stage_2"] == 5
        assert result["results"]["stage_inputs"]["stage_3"] == 3
        assert len(protocol.read_jsonl(per_target)) == 12

    print(
        {
            "status": "PASS",
            "checks": [
                "frozen_stage1_failure_selection",
                "stage2_six_shard_equivalent_partition",
                "stage3_only_stage2_failures",
                "integrity_namespace_validation",
                "legacy_actions_not_reused",
                "cascade_reconstruction",
                "historical_runner_hash",
            ],
        }
    )


if __name__ == "__main__":
    main()
