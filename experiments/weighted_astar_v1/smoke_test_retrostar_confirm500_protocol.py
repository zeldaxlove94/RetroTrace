#!/usr/bin/env python3
"""Synthetic end-to-end regression for the frozen Retro*-0 protocol."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import tempfile
from pathlib import Path

import retrostar_confirm500_protocol as protocol


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, values) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(value) + "\n" for value in values),
        encoding="utf-8",
    )


def distribute(total: int, records: int) -> list[int]:
    base, remainder = divmod(total, records)
    return [base + (index < remainder) for index in range(records)]


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(dir=repo_root) as temporary:
        root = Path(temporary)
        targets = root / "targets.jsonl"
        stock = root / "stock.txt"
        model_manifest = root / "model_manifest.json"
        source_manifest = root / "source_manifest.json"
        manifest_path = root / "protocol_manifest.json"
        target_rows = [
            {"target_id": f"target-{index:03d}", "product_smiles": "CC"}
            for index in range(500)
        ]
        write_jsonl(targets, target_rows)
        stock.write_text("C\n", encoding="utf-8")
        write_json(
            model_manifest,
            {"schema": "dgta-weighted-astar-model-manifest-v1", "fingerprint": "fixture"},
        )
        write_json(
            source_manifest,
            {
                "schema": protocol.SOURCE_SCHEMA,
                "assets": {
                    "targets": {"sha256": protocol.sha256_file(targets)},
                    "stock": {"sha256": protocol.sha256_file(stock)},
                    "model_manifest": {
                        "sha256": protocol.sha256_file(model_manifest),
                        "fingerprint": "fixture",
                    },
                },
            },
        )
        with contextlib.redirect_stdout(io.StringIO()):
            protocol.command_freeze(
                argparse.Namespace(
                    source_manifest=source_manifest,
                    targets=targets,
                    stock=stock,
                    model_manifest=model_manifest,
                    repo_root=repo_root,
                    output=manifest_path,
                )
            )
        manifest = protocol.read_json(manifest_path)
        ids = [row["target_id"] for row in target_rows]
        summary_paths = []
        for shard_index in range(2):
            shard_ids = [
                target_id
                for position, target_id in enumerate(ids)
                if position % 2 == shard_index
            ]
            detail_rows = []
            for target_id in shard_ids:
                source_position = int(target_id.split("-")[1])
                success = source_position < 350
                detail_rows.append(
                    {
                        "target_id": target_id,
                        "success": success,
                        "stock_connected": success,
                        "elapsed_seconds": 1.0,
                        "reaction_count": 2 if success else None,
                        "syntheseus_model_calls": 10,
                        "dgta_model_calls": 10,
                        "dgta_persistent_cache_hits": 0,
                    }
                )
            frozen = manifest["frozen_search"]
            run_config = {
                "claim_policy": protocol.CLAIM_POLICY,
                "algorithm": frozen["algorithm"],
                "value_function": frozen["value_function"],
                "reaction_cost": frozen["reaction_cost"],
                "stop_condition": frozen["stop_condition"],
                "model_call_limit": 100,
                "time_limit_seconds": 300.0,
                "seed": 42,
                "branch_mode": "dual",
                "probability_mode": "branch_balanced",
                "ranking_mode": "generator_score",
                "selected_target_ids": shard_ids,
                "max_targets": 250,
                "shard_index": shard_index,
                "num_shards": 2,
                "targets_sha256": protocol.sha256_file(targets),
                "stock_sha256": protocol.sha256_file(stock),
                "manifest_fingerprint": "fixture",
                "cache_namespace": frozen["expected_cache_namespace"],
                "cache_policy": "confirmatory_per_shard_persistent_cache",
                "runner_sha256": manifest["software"]["code"][
                    "experiments/weighted_astar_v1/run_syntheseus_retrostar_pilot.py"
                ]["sha256"],
            }
            summary_path = root / f"shard_{shard_index}.json"
            write_json(
                summary_path,
                {
                    "schema": protocol.RAW_SCHEMA,
                    "claim_policy": protocol.CLAIM_POLICY,
                    "run_config": run_config,
                    "counts": {
                        "completed": 250,
                        "search_success": sum(row["success"] for row in detail_rows),
                        "stock_connected_route": sum(row["stock_connected"] for row in detail_rows),
                    },
                    "totals": {
                        "request_limit_overshoot": 0,
                        "syntheseus_model_calls": 2500,
                    },
                    "targets": detail_rows,
                },
            )
            summary_paths.append(summary_path)
        combined_path = root / "summary.json"
        with contextlib.redirect_stdout(io.StringIO()):
            protocol.command_combine(
                argparse.Namespace(
                    manifest=manifest_path,
                    targets=targets,
                    summary=summary_paths,
                    repo_root=repo_root,
                    output=combined_path,
                )
            )
        combined = protocol.read_json(combined_path)
        assert combined["records"] == 500
        assert combined["counts"]["stock_connected_route"] == 350
        assert combined["totals"]["syntheseus_model_calls"] == 5000

        weighted_requests = distribute(19014, 500)
        cascade_requests = distribute(36335, 500)
        cascade_rows = []
        for index, target_id in enumerate(ids):
            weighted_success = index < 398
            cascade_success = index < 444
            cascade_rows.append(
                {
                    "target_id": target_id,
                    "simplified_generator_balanced": {
                        "selected_stage": 1 if weighted_success else (2 if cascade_success else None),
                        "success": cascade_success,
                        "stage_requests": {"stage_1": weighted_requests[index]},
                        "expansion_requests": cascade_requests[index],
                    },
                }
            )
        cascade_path = root / "cascade.json"
        write_json(
            cascade_path,
            {"schema": protocol.CASCADE_SCHEMA, "records": 500, "targets": cascade_rows},
        )
        comparison_path = root / "paired_comparison.json"
        with contextlib.redirect_stdout(io.StringIO()):
            protocol.command_compare(
                argparse.Namespace(
                    retrostar_summary=combined_path,
                    cascade_comparison=cascade_path,
                    output=comparison_path,
                )
            )
        comparison = protocol.read_json(comparison_path)
        assert comparison["methods"]["retrostar_zero"]["successes"] == 350
        assert comparison["methods"]["simplified_weighted_astar_stage1"]["successes"] == 398
        assert comparison["pairwise"]["retrostar_vs_simplified_weighted_astar_stage1"]["second_only"] == 48
    print(
        {
            "status": "PASS",
            "checks": [
                "freeze_assets_and_software",
                "two_shard_target_coverage",
                "request_budget_audit",
                "paired_weighted_astar_comparison",
            ],
        }
    )


if __name__ == "__main__":
    main()
