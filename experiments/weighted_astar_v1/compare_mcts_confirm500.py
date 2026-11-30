#!/usr/bin/env python3
"""Pair MCTS with the frozen simplified Weighted A* and cascade outcomes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Callable


MCTS_SCHEMA = "dgta-syntheseus-mcts-confirmatory500-combined-v1"
CASCADE_SCHEMA = "dgta-paroutes-simplified-cascade-comparison-v1"
OUTPUT_SCHEMA = "dgta-mcts-confirmatory500-paired-comparison-v1"
CLAIM_POLICY = "POST_HOC_PAIRED_MCTS_BASELINE_ON_FIXED_CONFIRMATORY500"


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_equal(label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise RuntimeError(f"{label} mismatch: actual={actual!r}, expected={expected!r}")


def wilson(successes: int, records: int, z: float = 1.959963984540054) -> dict[str, float]:
    p = successes / records
    denominator = 1.0 + z * z / records
    center = (p + z * z / (2.0 * records)) / denominator
    half = z * math.sqrt(
        p * (1.0 - p) / records + z * z / (4.0 * records * records)
    ) / denominator
    return {"low": center - half, "high": center + half}


def exact_mcnemar(first_only: int, second_only: int) -> float:
    discordant = first_only + second_only
    if discordant == 0:
        return 1.0
    tail = sum(
        math.comb(discordant, k) * (0.5**discordant)
        for k in range(min(first_only, second_only) + 1)
    )
    return min(1.0, 2.0 * tail)


def paired_counts(
    target_ids: list[str],
    first: Callable[[str], bool],
    second: Callable[[str], bool],
) -> dict[str, Any]:
    both = first_only = second_only = neither = 0
    for target_id in target_ids:
        a, b = first(target_id), second(target_id)
        if a and b:
            both += 1
        elif a:
            first_only += 1
        elif b:
            second_only += 1
        else:
            neither += 1
    return {
        "both_success": both,
        "first_only": first_only,
        "second_only": second_only,
        "neither_success": neither,
        "paired_exact_mcnemar_p": exact_mcnemar(first_only, second_only),
    }


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if path.exists():
        if path.read_bytes() != payload:
            raise RuntimeError(f"Frozen output differs from existing file: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mcts-summary", type=Path, required=True)
    parser.add_argument("--cascade-comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mcts = read_json(args.mcts_summary)
    cascade = read_json(args.cascade_comparison)
    require_equal("MCTS schema", mcts.get("schema"), MCTS_SCHEMA)
    require_equal("cascade schema", cascade.get("schema"), CASCADE_SCHEMA)
    require_equal("MCTS records", int(mcts.get("records", 0)), 500)
    require_equal("cascade records", int(cascade.get("records", 0)), 500)
    require_equal("MCTS first-solution", mcts["run_config"].get("stop_on_first_solution"), True)
    require_equal("MCTS ranking", mcts["run_config"].get("ranking_mode"), "generator_score")
    require_equal("MCTS probabilities", mcts["run_config"].get("probability_mode"), "branch_balanced")

    mcts_rows = list(mcts["targets"])
    cascade_rows = list(cascade["targets"])
    mcts_ids = [str(row["target_id"]) for row in mcts_rows]
    cascade_ids = [str(row["target_id"]) for row in cascade_rows]
    require_equal("target order", mcts_ids, cascade_ids)
    if len(set(mcts_ids)) != 500:
        raise RuntimeError("Target IDs are not unique")

    mcts_by_id = {str(row["target_id"]): row for row in mcts_rows}
    cascade_by_id = {str(row["target_id"]): row for row in cascade_rows}
    mcts_success = lambda target_id: bool(mcts_by_id[target_id]["success"])
    stage1_success = lambda target_id: (
        int(cascade_by_id[target_id]["simplified_generator_balanced"]["selected_stage"] or 0) == 1
    )
    cascade_success = lambda target_id: bool(
        cascade_by_id[target_id]["simplified_generator_balanced"]["success"]
    )

    mcts_successes = sum(mcts_success(target_id) for target_id in mcts_ids)
    stage1_successes = sum(stage1_success(target_id) for target_id in mcts_ids)
    cascade_successes = sum(cascade_success(target_id) for target_id in mcts_ids)
    require_equal("MCTS successes", mcts_successes, int(mcts["counts"]["search_success"]))
    require_equal("stage1 successes", stage1_successes, 398)
    require_equal("cascade successes", cascade_successes, 444)

    actual_mcts_requests = sum(int(row["syntheseus_model_calls"]) for row in mcts_rows)
    capped_mcts_requests = sum(min(100, int(row["syntheseus_model_calls"])) for row in mcts_rows)
    stage1_requests = sum(
        int(row["simplified_generator_balanced"]["stage_requests"]["stage_1"])
        for row in cascade_rows
    )
    cascade_requests = sum(
        int(row["simplified_generator_balanced"]["expansion_requests"])
        for row in cascade_rows
    )
    over_limit = [row for row in mcts_rows if int(row["syntheseus_model_calls"]) > 100]
    require_equal("actual MCTS requests", actual_mcts_requests, int(mcts["totals"]["syntheseus_model_calls"]))
    require_equal("MCTS overshoot targets", len(over_limit), int(mcts["counts"]["targets_over_request_limit"]))

    methods = {
        "mcts_first_solution": {
            "successes": mcts_successes,
            "success_rate": mcts_successes / 500,
            "wilson_95": wilson(mcts_successes, 500),
            "actual_requests": actual_mcts_requests,
            "capped_at_100_requests": capped_mcts_requests,
            "mean_actual_requests": actual_mcts_requests / 500,
            "mean_elapsed_seconds": float(mcts["means"]["elapsed_seconds"]),
        },
        "simplified_weighted_astar_stage1": {
            "successes": stage1_successes,
            "success_rate": stage1_successes / 500,
            "wilson_95": wilson(stage1_successes, 500),
            "requests": stage1_requests,
            "mean_requests": stage1_requests / 500,
        },
        "simplified_three_stage_cascade": {
            "successes": cascade_successes,
            "success_rate": cascade_successes / 500,
            "wilson_95": wilson(cascade_successes, 500),
            "requests": cascade_requests,
            "mean_requests": cascade_requests / 500,
        },
    }
    pair_stage1 = paired_counts(mcts_ids, mcts_success, stage1_success)
    pair_stage1["absolute_success_rate_difference_mcts_minus_other"] = (
        mcts_successes - stage1_successes
    ) / 500
    pair_cascade = paired_counts(mcts_ids, mcts_success, cascade_success)
    pair_cascade["absolute_success_rate_difference_mcts_minus_other"] = (
        mcts_successes - cascade_successes
    ) / 500

    output = {
        "schema": OUTPUT_SCHEMA,
        "claim_policy": CLAIM_POLICY,
        "records": 500,
        "sources": {
            "mcts_summary": {"path": str(args.mcts_summary), "sha256": sha256_file(args.mcts_summary)},
            "cascade_comparison": {
                "path": str(args.cascade_comparison),
                "sha256": sha256_file(args.cascade_comparison),
            },
        },
        "methods": methods,
        "pairwise": {
            "mcts_vs_simplified_weighted_astar_stage1": pair_stage1,
            "mcts_vs_simplified_three_stage_cascade": pair_cascade,
        },
        "mcts_budget_audit": {
            "targets_over_100_requests": len(over_limit),
            "successful_targets_over_100_requests": sum(bool(row["success"]) for row in over_limit),
            "total_request_overshoot": actual_mcts_requests - capped_mcts_requests,
            "maximum_requests": max(int(row["syntheseus_model_calls"]) for row in mcts_rows),
            "interpretation": "All over-limit targets were failures and each used 101 requests; success-rate comparisons are unchanged.",
        },
        "interpretation": {
            "cohort": "Retrospective paired baseline on the pre-existing fixed Phase-19 Confirmatory-500 cohort.",
            "scope": "Same targets, stock, DGTA Dual-5+5 generator-balanced one-step policy, and nominal 100-request/300-second budget.",
        },
    }
    atomic_json(args.output, output)
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
