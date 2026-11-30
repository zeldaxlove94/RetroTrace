#!/usr/bin/env python3
"""CPU regression checks for the Phase-29 resource audit."""

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import analyze_confirm500_resources as audit


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def synthetic_end_to_end() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        ids = [f"t{index:03d}" for index in range(500)]
        targets_path = root / "targets.jsonl"
        targets_path.write_text(
            "".join(json.dumps({"target_id": target_id}) + "\n" for target_id in ids),
            encoding="utf-8",
        )

        weighted_requests = [39 if index < 14 else 38 for index in range(500)]
        meea_requests = [45 if index < 255 else 44 for index in range(500)]
        mcts_requests = [58 if index < 457 else 57 for index in range(500)]
        weighted_rows = [
            {
                "target_id": target_id,
                "success": index < 398,
                "stock_connected": index < 398,
                "termination": "success" if index < 398 else "expansion_limit",
                "elapsed_seconds": 10.0 + index / 100.0,
                "expansion_requests": weighted_requests[index],
            }
            for index, target_id in enumerate(ids)
        ]
        meea_rows = [
            {
                "target_id": target_id,
                "success": index < 356,
                "stock_connected": index < 356,
                "termination": "success" if index < 356 else "expansion_limit",
                "elapsed_seconds": 12.0 + index / 100.0,
                "expansion_requests": meea_requests[index],
            }
            for index, target_id in enumerate(ids)
        ]
        mcts_rows = [
            {
                "target_id": target_id,
                "success": index < 290,
                "stock_connected": index < 290,
                "elapsed_seconds": 15.0 + index / 100.0,
                "syntheseus_model_calls": mcts_requests[index],
            }
            for index, target_id in enumerate(ids)
        ]
        weighted_path = root / "weighted.json"
        write_json(
            weighted_path,
            {
                "schema": "dgta-paroutes-simplified-policy-confirm-summary-v1",
                "mode": "simplified_generator_balanced",
                "targets": weighted_rows,
            },
        )
        phase19_rows = [
            {
                "target_id": target_id,
                "simplified_generator_balanced": {
                    "success": index < 398,
                    "expansion_requests": weighted_requests[index],
                },
            }
            for index, target_id in enumerate(ids)
        ]
        phase19_path = root / "phase19.json"
        write_json(
            phase19_path,
            {
                "schema": "dgta-paroutes-simplified-policy-confirm-comparison-v1",
                "source_hashes": {
                    "simplified_generator_balanced": audit.file_hash(weighted_path)
                },
                "targets": phase19_rows,
            },
        )
        mcts_path = root / "mcts.json"
        write_json(
            mcts_path,
            {
                "schema": "dgta-syntheseus-mcts-confirmatory500-combined-v1",
                "targets": mcts_rows,
            },
        )
        meea_path = root / "meea.json"
        write_json(
            meea_path,
            {
                "schema": "dgta-meea-shared-heuristic-confirmatory500-combined-v1",
                "targets": meea_rows,
            },
        )

        # Stage 1 successes use the exact Weighted requests. The remaining 102
        # targets consume 21,197 logical requests, closing the frozen total.
        cascade_rows = []
        remaining_total = 36335 - sum(weighted_requests[:398])
        fallback_totals = [
            remaining_total // 102 + (index < remaining_total % 102)
            for index in range(102)
        ]
        for index, target_id in enumerate(ids):
            if index < 398:
                selected_stage = 1
                total = weighted_requests[index]
                stage_requests = {"stage_1": total, "stage_2": 0, "stage_3": 0}
            else:
                position = index - 398
                selected_stage = 2 if position < 24 else 3 if position < 46 else None
                total = fallback_totals[position]
                stage_one = weighted_requests[index]
                stage_two = 100
                stage_requests = {
                    "stage_1": stage_one,
                    "stage_2": stage_two,
                    "stage_3": total - stage_one - stage_two,
                }
            cascade_rows.append(
                {
                    "target_id": target_id,
                    "simplified_generator_balanced": {
                        "success": index < 444,
                        "selected_stage": selected_stage,
                        "expansion_requests": total,
                        "stage_requests": stage_requests,
                    },
                }
            )
        cascade_path = root / "cascade.json"
        write_json(
            cascade_path,
            {
                "schema": "dgta-paroutes-simplified-cascade-comparison-v1",
                "targets": cascade_rows,
            },
        )
        quality_path = root / "quality.json"
        write_json(
            quality_path,
            {
                "schema": "dgta-paroutes-confirm500-route-quality-v1",
                "methods": {
                    method: {"successes": successes}
                    for method, (successes, _requests) in audit.EXPECTED_TOTALS.items()
                },
            },
        )

        audit.EXPECTED_TARGETS_SHA256 = audit.file_hash(targets_path)
        audit.EXPECTED_PHASE19_SHA256 = audit.file_hash(phase19_path)
        audit.EXPECTED_MCTS_SHA256 = audit.file_hash(mcts_path)
        audit.EXPECTED_MEEA_SHA256 = audit.file_hash(meea_path)
        audit.EXPECTED_CASCADE_SHA256 = audit.file_hash(cascade_path)
        audit.EXPECTED_ROUTE_QUALITY_SHA256 = audit.file_hash(quality_path)
        output_dir = root / "output"
        original_argv = sys.argv
        try:
            sys.argv = [
                "analyze_confirm500_resources.py",
                "--targets", str(targets_path),
                "--weighted-summary", str(weighted_path),
                "--phase19-comparison", str(phase19_path),
                "--mcts-summary", str(mcts_path),
                "--meea-summary", str(meea_path),
                "--cascade-comparison", str(cascade_path),
                "--route-quality-summary", str(quality_path),
                "--output-dir", str(output_dir),
                "--bootstrap-samples", "20",
            ]
            with contextlib.redirect_stdout(io.StringIO()):
                audit.main()
        finally:
            sys.argv = original_argv
        summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["methods"]["simplified_weighted_astar_stage1"]["successes"] == 398
        assert summary["methods"]["simplified_three_stage_cascade"]["successes"] == 444
        assert summary["cascade_increment_over_weighted"]["additional_successes"] == 46
        assert (output_dir / "per_target_resource_audit.jsonl").is_file()
        assert (output_dir / "request_budget_curve.csv").is_file()


def main() -> None:
    assert audit.percentile([1, 2, 3, 4], 0.5) == 2.5
    stats = audit.distribution([1, 2, 3, 4])
    assert stats["mean"] == 2.5
    assert stats["p25"] == 1.75
    assert stats["p75"] == 3.25
    ci = audit.bootstrap_mean_ci([1, 2, 3, 4], samples=500)
    assert ci is not None and ci["low"] <= ci["mean"] <= ci["high"]
    assert audit.wilson(50, 100)["low"] < 0.5 < audit.wilson(50, 100)["high"]
    assert audit.mcts_outcome(True, 8, 2.0) == "success"
    assert audit.mcts_outcome(False, 100, 20.0) == "request_limit_boundary"
    assert audit.mcts_outcome(False, 20, 300.0) == "time_limit_boundary"
    assert audit.mcts_outcome(False, 20, 20.0) == "ended_without_solution_below_observed_limits"
    rows = [
        {"success": True, "requests": 8},
        {"success": True, "requests": 30},
        {"success": False, "requests": 100},
    ]
    curve = audit.budget_curve(rows, budgets=(10, 25, 50, 100))
    assert [row["successes_observed_by_budget"] for row in curve] == [1, 1, 2, 2]
    synthetic_end_to_end()
    print({
        "status": "PASS",
        "checks": [
            "type7_percentiles",
            "distribution_summary",
            "deterministic_bootstrap_ci",
            "wilson_interval",
            "mcts_boundary_classes",
            "observed_request_budget_curve",
            "synthetic_500_target_end_to_end",
        ],
    })


if __name__ == "__main__":
    main()
