#!/usr/bin/env python3
"""Post-hoc resource, budget-curve, and failure audit for Confirmatory-500."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


SCHEMA = "dgta-paroutes-confirm500-resource-failure-audit-v1"
CLAIM_POLICY = "POST_HOC_RESOURCE_AND_FAILURE_AUDIT_ON_FIXED_CONFIRMATORY500"
EXPECTED_TARGETS_SHA256 = "2e0bd9e0c8dcbbba55081e94b50667e064e07da886fa11107baa686764420e15"
EXPECTED_PHASE19_SHA256 = "166cef105168115bacd2761bcb1d5f04b7c879e7c9b5b0cf208eea32c6f1d876"
EXPECTED_MCTS_SHA256 = "fc516228c35fc136fc8336b68d7152e247484d186d266a76df974616645ba7f4"
EXPECTED_MEEA_SHA256 = "16398a27032f66afca06e407e8782cb1415eb97ae195d3b54a9faa283a334415"
EXPECTED_CASCADE_SHA256 = "02182d44a7ece6047a9c93a71ee46937b94abef0005021cf9bc4ed456de6717e"
EXPECTED_ROUTE_QUALITY_SHA256 = "7921e3c927a796500b4b8181be5c9aa070ef8e6cc6fc22e1ae76b2f0b1212d68"
BUDGETS = (10, 25, 50, 75, 100, 150, 200, 300)
METHODS = (
    "mcts_first_solution",
    "meea_shared_heuristic",
    "simplified_weighted_astar_stage1",
    "simplified_three_stage_cascade",
)
EXPECTED_TOTALS = {
    "mcts_first_solution": (290, 28957),
    "meea_shared_heuristic": (356, 22255),
    "simplified_weighted_astar_stage1": (398, 19014),
    "simplified_three_stage_cascade": (444, 36335),
}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise RuntimeError(f"{label}: actual={actual!r}, expected={expected!r}")


def percentile(values: Iterable[float], probability: float) -> float | None:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def distribution(values: Iterable[float]) -> dict[str, float | int | None]:
    data = [float(value) for value in values]
    if not data:
        return {"count": 0, "mean": None, "sd": None, "min": None, "p25": None,
                "median": None, "p75": None, "p90": None, "p95": None, "max": None}
    return {
        "count": len(data),
        "mean": statistics.fmean(data),
        "sd": statistics.pstdev(data),
        "min": min(data),
        "p25": percentile(data, 0.25),
        "median": percentile(data, 0.50),
        "p75": percentile(data, 0.75),
        "p90": percentile(data, 0.90),
        "p95": percentile(data, 0.95),
        "max": max(data),
    }


def bootstrap_mean_ci(
    values: Iterable[float], seed: int = 42, samples: int = 10000
) -> dict[str, float | int] | None:
    data = [float(value) for value in values]
    if not data:
        return None
    rng = random.Random(seed)
    size = len(data)
    estimates = sorted(
        sum(data[rng.randrange(size)] for _ in range(size)) / size
        for _ in range(samples)
    )
    return {
        "mean": statistics.fmean(data),
        "low": estimates[int(0.025 * samples)],
        "high": estimates[min(samples - 1, int(0.975 * samples))],
        "samples": samples,
    }


def wilson(successes: int, records: int, z: float = 1.959963984540054) -> dict[str, float]:
    proportion = successes / records
    denominator = 1.0 + z * z / records
    centre = (proportion + z * z / (2.0 * records)) / denominator
    radius = z * math.sqrt(
        proportion * (1.0 - proportion) / records + z * z / (4.0 * records * records)
    ) / denominator
    return {"rate": proportion, "low": centre - radius, "high": centre + radius}


def mcts_outcome(success: bool, requests: int, elapsed: float) -> str:
    if success:
        return "success"
    if requests >= 100:
        return "request_limit_boundary"
    if elapsed >= 300.0:
        return "time_limit_boundary"
    return "ended_without_solution_below_observed_limits"


def budget_curve(rows: list[dict[str, Any]], budgets: Iterable[int] = BUDGETS) -> list[dict[str, Any]]:
    output = []
    for budget in budgets:
        successes = sum(
            bool(row["success"]) and int(row["requests"]) <= budget for row in rows
        )
        output.append(
            {
                "logical_request_budget": int(budget),
                "successes_observed_by_budget": successes,
                "wilson_95": wilson(successes, len(rows)),
            }
        )
    return output


def method_summary(
    rows: list[dict[str, Any]], seed: int, bootstrap_samples: int = 10000
) -> dict[str, Any]:
    successes = [row for row in rows if row["success"]]
    failures = [row for row in rows if not row["success"]]
    requests = [float(row["requests"]) for row in rows]
    elapsed = [float(row["elapsed_seconds"]) for row in rows if row["elapsed_seconds"] is not None]
    total_requests = sum(int(value) for value in requests)
    return {
        "records": len(rows),
        "successes": len(successes),
        "success_rate_wilson_95": wilson(len(successes), len(rows)),
        "logical_requests": {
            "total": total_requests,
            "per_success": total_requests / len(successes),
            "successes_per_1000": 1000.0 * len(successes) / total_requests,
            "all_targets": distribution(requests),
            "successful_targets": distribution(row["requests"] for row in successes),
            "failed_targets": distribution(row["requests"] for row in failures),
            "bootstrap_mean_95": bootstrap_mean_ci(
                requests, seed=seed, samples=bootstrap_samples
            ),
        },
        "elapsed_seconds": {
            "availability": "all_targets" if len(elapsed) == len(rows) else "not_available",
            "all_targets": distribution(elapsed) if elapsed else None,
            "successful_targets": distribution(
                row["elapsed_seconds"] for row in successes if row["elapsed_seconds"] is not None
            ) if elapsed else None,
            "failed_targets": distribution(
                row["elapsed_seconds"] for row in failures if row["elapsed_seconds"] is not None
            ) if elapsed else None,
            "bootstrap_mean_95": bootstrap_mean_ci(
                elapsed, seed=seed + 1000, samples=bootstrap_samples
            ) if elapsed else None,
        },
        "outcomes": dict(sorted(Counter(str(row["outcome"]) for row in rows).items())),
        "success_by_logical_request_budget": budget_curve(rows),
    }


def paired_request_difference(
    by_method: dict[str, list[dict[str, Any]]],
    first: str,
    second: str,
    seed: int,
    bootstrap_samples: int = 10000,
) -> dict[str, Any]:
    first_index = {row["target_id"]: row for row in by_method[first]}
    second_index = {row["target_id"]: row for row in by_method[second]}
    require(f"paired IDs {first}/{second}", set(first_index), set(second_index))
    target_ids = sorted(first_index)
    all_differences = [
        int(first_index[target_id]["requests"]) - int(second_index[target_id]["requests"])
        for target_id in target_ids
    ]
    common_success_ids = [
        target_id for target_id in target_ids
        if first_index[target_id]["success"] and second_index[target_id]["success"]
    ]
    common_differences = [
        int(first_index[target_id]["requests"]) - int(second_index[target_id]["requests"])
        for target_id in common_success_ids
    ]
    return {
        "first": first,
        "second": second,
        "difference_definition": "first logical requests minus second logical requests",
        "all_500_targets": bootstrap_mean_ci(
            all_differences, seed=seed, samples=bootstrap_samples
        ),
        "common_successes": len(common_success_ids),
        "common_success_targets": bootstrap_mean_ci(
            common_differences, seed=seed + 1, samples=bootstrap_samples
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--weighted-summary", type=Path, required=True)
    parser.add_argument("--phase19-comparison", type=Path, required=True)
    parser.add_argument("--mcts-summary", type=Path, required=True)
    parser.add_argument("--meea-summary", type=Path, required=True)
    parser.add_argument("--cascade-comparison", type=Path, required=True)
    parser.add_argument("--route-quality-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_paths = {
        "targets": args.targets,
        "weighted_summary": args.weighted_summary,
        "phase19_comparison": args.phase19_comparison,
        "mcts_summary": args.mcts_summary,
        "meea_summary": args.meea_summary,
        "cascade_comparison": args.cascade_comparison,
        "route_quality_summary": args.route_quality_summary,
    }
    for path in source_paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    hashes = {name: file_hash(path) for name, path in source_paths.items()}
    require("targets SHA256", hashes["targets"], EXPECTED_TARGETS_SHA256)
    require("Phase19 comparison SHA256", hashes["phase19_comparison"], EXPECTED_PHASE19_SHA256)
    require("MCTS SHA256", hashes["mcts_summary"], EXPECTED_MCTS_SHA256)
    require("MEEA SHA256", hashes["meea_summary"], EXPECTED_MEEA_SHA256)
    require("cascade SHA256", hashes["cascade_comparison"], EXPECTED_CASCADE_SHA256)
    require("route quality SHA256", hashes["route_quality_summary"], EXPECTED_ROUTE_QUALITY_SHA256)

    targets = load_jsonl(args.targets)
    require("target records", len(targets), 500)
    target_ids = [str(row["target_id"]) for row in targets]
    require("unique target IDs", len(set(target_ids)), 500)

    weighted = load_json(args.weighted_summary)
    phase19 = load_json(args.phase19_comparison)
    mcts = load_json(args.mcts_summary)
    meea = load_json(args.meea_summary)
    cascade = load_json(args.cascade_comparison)
    route_quality = load_json(args.route_quality_summary)
    require("weighted schema", weighted.get("schema"), "dgta-paroutes-simplified-policy-confirm-summary-v1")
    require("weighted mode", weighted.get("mode"), "simplified_generator_balanced")
    require("phase19 schema", phase19.get("schema"), "dgta-paroutes-simplified-policy-confirm-comparison-v1")
    require("MCTS schema", mcts.get("schema"), "dgta-syntheseus-mcts-confirmatory500-combined-v1")
    require("MEEA schema", meea.get("schema"), "dgta-meea-shared-heuristic-confirmatory500-combined-v1")
    require("cascade schema", cascade.get("schema"), "dgta-paroutes-simplified-cascade-comparison-v1")
    require("route quality schema", route_quality.get("schema"), "dgta-paroutes-confirm500-route-quality-v1")
    require(
        "weighted source hash frozen by Phase19",
        hashes["weighted_summary"],
        phase19["source_hashes"]["simplified_generator_balanced"],
    )

    def index(document: dict[str, Any], label: str) -> dict[str, dict[str, Any]]:
        rows = document["targets"]
        require(f"{label} records", len(rows), 500)
        indexed = {str(row["target_id"]): row for row in rows}
        require(f"{label} target IDs", set(indexed), set(target_ids))
        return indexed

    weighted_index = index(weighted, "weighted")
    phase19_index = index(phase19, "phase19")
    mcts_index = index(mcts, "MCTS")
    meea_index = index(meea, "MEEA")
    cascade_index = index(cascade, "cascade")

    by_method: dict[str, list[dict[str, Any]]] = {method: [] for method in METHODS}
    per_target = []
    for target_id in target_ids:
        weighted_source = weighted_index[target_id]
        weighted_success = bool(weighted_source["stock_connected"])
        weighted_requests = int(weighted_source["expansion_requests"])
        phase19_source = phase19_index[target_id]["simplified_generator_balanced"]
        require(f"Phase19 weighted success {target_id}", bool(phase19_source["success"]), weighted_success)
        require(f"Phase19 weighted requests {target_id}", int(phase19_source["expansion_requests"]), weighted_requests)

        mcts_source = mcts_index[target_id]
        mcts_success = bool(mcts_source["success"])
        require(f"MCTS stock connection {target_id}", bool(mcts_source["stock_connected"]), mcts_success)
        mcts_requests = int(mcts_source["syntheseus_model_calls"])
        mcts_elapsed = float(mcts_source["elapsed_seconds"])

        meea_source = meea_index[target_id]
        meea_success = bool(meea_source["stock_connected"])
        meea_requests = int(meea_source["expansion_requests"])

        cascade_source = cascade_index[target_id]["simplified_generator_balanced"]
        cascade_success = bool(cascade_source["success"])
        cascade_requests = int(cascade_source["expansion_requests"])
        selected_stage = cascade_source.get("selected_stage")
        cascade_outcome = (
            f"stage_{int(selected_stage)}_success"
            if selected_stage is not None
            else "all_three_stages_failed"
        )
        require(
            f"cascade Stage1 requests {target_id}",
            int(cascade_source["stage_requests"]["stage_1"]),
            weighted_requests,
        )

        rows = {
            "mcts_first_solution": {
                "target_id": target_id,
                "success": mcts_success,
                "requests": mcts_requests,
                "elapsed_seconds": mcts_elapsed,
                "outcome": mcts_outcome(mcts_success, mcts_requests, mcts_elapsed),
            },
            "meea_shared_heuristic": {
                "target_id": target_id,
                "success": meea_success,
                "requests": meea_requests,
                "elapsed_seconds": float(meea_source["elapsed_seconds"]),
                "outcome": str(meea_source["termination"]),
            },
            "simplified_weighted_astar_stage1": {
                "target_id": target_id,
                "success": weighted_success,
                "requests": weighted_requests,
                "elapsed_seconds": float(weighted_source["elapsed_seconds"]),
                "outcome": str(weighted_source["termination"]),
            },
            "simplified_three_stage_cascade": {
                "target_id": target_id,
                "success": cascade_success,
                "requests": cascade_requests,
                "elapsed_seconds": None,
                "outcome": cascade_outcome,
                "stage_requests": cascade_source["stage_requests"],
            },
        }
        for method, row in rows.items():
            by_method[method].append(row)
        per_target.append({"target_id": target_id, "methods": rows})

    for method, rows in by_method.items():
        actual = (sum(row["success"] for row in rows), sum(int(row["requests"]) for row in rows))
        require(f"frozen totals {method}", actual, EXPECTED_TOTALS[method])
        require(
            f"route-quality successes {method}",
            int(route_quality["methods"][method]["successes"]),
            actual[0],
        )

    method_summaries = {
        method: method_summary(
            rows,
            seed=42 + index_value * 100,
            bootstrap_samples=args.bootstrap_samples,
        )
        for index_value, (method, rows) in enumerate(by_method.items())
    }
    weighted_total = method_summaries["simplified_weighted_astar_stage1"]["logical_requests"]["total"]
    cascade_total = method_summaries["simplified_three_stage_cascade"]["logical_requests"]["total"]
    extra_successes = (
        method_summaries["simplified_three_stage_cascade"]["successes"]
        - method_summaries["simplified_weighted_astar_stage1"]["successes"]
    )
    extra_requests = cascade_total - weighted_total

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_target_path = args.output_dir / "per_target_resource_audit.jsonl"
    with per_target_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in per_target:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    curve_path = args.output_dir / "request_budget_curve.csv"
    with curve_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("method", "logical_request_budget", "successes_observed_by_budget", "success_rate", "wilson_low", "wilson_high"),
        )
        writer.writeheader()
        for method in METHODS:
            for point in method_summaries[method]["success_by_logical_request_budget"]:
                writer.writerow({
                    "method": method,
                    "logical_request_budget": point["logical_request_budget"],
                    "successes_observed_by_budget": point["successes_observed_by_budget"],
                    "success_rate": point["wilson_95"]["rate"],
                    "wilson_low": point["wilson_95"]["low"],
                    "wilson_high": point["wilson_95"]["high"],
                })

    summary = {
        "schema": SCHEMA,
        "claim_policy": CLAIM_POLICY,
        "records": 500,
        "scope": {
            "request_curve": "Observed first-solution attainment by logical request count in the already frozen runs; it is descriptive, not a counterfactual rerun at each budget.",
            "elapsed_time": "Historical warm/persistent-cache timings are descriptive and are not claimed as fair wall-clock benchmarks.",
            "mcts_failure_labels": "MCTS summaries lack an explicit termination enum; failure classes use observed request/time boundaries and are labelled as boundary classes, not causal diagnoses.",
            "cascade_elapsed": "Unavailable from the frozen logical cascade comparison; no wall-clock value is imputed.",
        },
        "sources": {
            name: {"path": str(source_paths[name]), "sha256": hashes[name]}
            for name in source_paths
        },
        "methods": method_summaries,
        "paired_logical_request_differences": {
            "weighted_minus_meea": paired_request_difference(
                by_method, "simplified_weighted_astar_stage1", "meea_shared_heuristic", 1042,
                bootstrap_samples=args.bootstrap_samples,
            ),
            "weighted_minus_mcts": paired_request_difference(
                by_method, "simplified_weighted_astar_stage1", "mcts_first_solution", 2042,
                bootstrap_samples=args.bootstrap_samples,
            ),
            "cascade_minus_weighted": paired_request_difference(
                by_method, "simplified_three_stage_cascade", "simplified_weighted_astar_stage1", 3042,
                bootstrap_samples=args.bootstrap_samples,
            ),
        },
        "cascade_increment_over_weighted": {
            "additional_successes": extra_successes,
            "additional_logical_requests": extra_requests,
            "logical_requests_per_additional_success": extra_requests / extra_successes,
            "additional_successes_per_1000_extra_requests": 1000.0 * extra_successes / extra_requests,
        },
        "outputs": {
            "per_target_jsonl": {"path": str(per_target_path), "sha256": file_hash(per_target_path)},
            "request_budget_curve_csv": {"path": str(curve_path), "sha256": file_hash(curve_path)},
        },
    }
    output_path = args.output_dir / "summary.json"
    output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
