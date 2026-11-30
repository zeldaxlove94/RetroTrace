#!/usr/bin/env python3
"""Compare Weighted A* with Retro*-0 and summarize a staged search cascade."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def target_map(summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row["target_id"]): row for row in summary["targets"]}


def solved(row: dict[str, Any]) -> bool:
    return bool(row.get("success") and row.get("stock_connected"))


def exact_mcnemar(only_a: int, only_b: int) -> float:
    discordant = only_a + only_b
    if discordant == 0:
        return 1.0
    lower = min(only_a, only_b)
    tail = sum(math.comb(discordant, k) for k in range(lower + 1)) / (
        2**discordant
    )
    return min(1.0, 2.0 * tail)


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weighted-summary", type=Path, required=True)
    parser.add_argument("--weighted-target-dir", type=Path, required=True)
    parser.add_argument("--global-summary", type=Path, required=True)
    parser.add_argument("--global-target-dir", type=Path, required=True)
    parser.add_argument("--conditional-summary", type=Path, required=True)
    parser.add_argument("--conditional-target-dir", type=Path, required=True)
    parser.add_argument("--overlap-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def detail_cost(path: Path, mode: str) -> dict[str, float]:
    detail = load(path)["result"]
    if mode == "weighted_astar":
        metrics = detail["metrics"]
        requests = int(metrics["expansion_requests"])
        elapsed = float(metrics["elapsed_seconds"])
    else:
        requests = int(detail.get("syntheseus_model_calls") or 0)
        elapsed = float(detail.get("elapsed_seconds") or 0.0)
    return {"requests": requests, "elapsed_seconds": elapsed}


def paired(
    ids: list[str],
    a: dict[str, dict[str, Any]],
    b: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    a_ids = {target_id for target_id in ids if solved(a[target_id])}
    b_ids = {target_id for target_id in ids if solved(b[target_id])}
    both = sorted(a_ids & b_ids)
    only_a = sorted(a_ids - b_ids)
    only_b = sorted(b_ids - a_ids)
    neither = sorted(set(ids) - (a_ids | b_ids))
    route_differences = [
        float(a[target_id]["reaction_count"])
        - float(b[target_id]["reaction_count"])
        for target_id in both
        if a[target_id].get("reaction_count") is not None
        and b[target_id].get("reaction_count") is not None
    ]
    return {
        "records": len(ids),
        "a_success": len(a_ids),
        "b_success": len(b_ids),
        "both": len(both),
        "only_a": len(only_a),
        "only_b": len(only_b),
        "neither": len(neither),
        "only_a_target_ids": only_a,
        "only_b_target_ids": only_b,
        "neither_target_ids": neither,
        "exact_mcnemar_p": exact_mcnemar(len(only_a), len(only_b)),
        "common_success_route_length": {
            "records": len(route_differences),
            "a_shorter": sum(value < 0 for value in route_differences),
            "equal": sum(value == 0 for value in route_differences),
            "a_longer": sum(value > 0 for value in route_differences),
            "mean_a_minus_b_reactions": mean(route_differences),
        },
    }


def relative_reduction(new: float, reference: float) -> float:
    return (reference - new) / reference if reference else 0.0


def main() -> None:
    args = parse_args()
    summary_paths = {
        "weighted_astar": args.weighted_summary,
        "global_retrostar": args.global_summary,
        "conditional_retrostar": args.conditional_summary,
    }
    summaries = {name: load(path) for name, path in summary_paths.items()}
    targets = {name: target_map(value) for name, value in summaries.items()}
    ids = list(targets["global_retrostar"])
    for name, values in targets.items():
        if set(values) != set(ids):
            raise RuntimeError(f"Target mismatch for {name}")

    weighted_config = summaries["weighted_astar"]["run_config"]
    global_config = summaries["global_retrostar"]["run_config"]
    conditional_config = summaries["conditional_retrostar"]["run_config"]
    if weighted_config.get("probability_mode") != "global_softmax":
        raise RuntimeError("Weighted A* must use global_softmax")
    if global_config.get("probability_mode", "global_softmax") != "global_softmax":
        raise RuntimeError("Primary Retro*-0 must use global_softmax")
    if conditional_config.get("probability_mode") != "branch_conditional_max":
        raise RuntimeError("Conditional Retro*-0 must use branch_conditional_max")
    for key in ("targets_sha256", "stock_sha256", "manifest_fingerprint"):
        values = {
            weighted_config.get(key),
            global_config.get(key),
            conditional_config.get(key),
        }
        if len(values) != 1:
            raise RuntimeError(f"Configuration mismatch for {key}: {values}")
    if int(weighted_config["max_expansion_requests"]) != int(
        global_config["model_call_limit"]
    ):
        raise RuntimeError("Weighted and Retro*-0 request budgets differ")
    if float(weighted_config["time_limit_seconds"]) != float(
        global_config["time_limit_seconds"]
    ):
        raise RuntimeError("Weighted and Retro*-0 time limits differ")

    target_dirs = {
        "weighted_astar": args.weighted_target_dir,
        "global_retrostar": args.global_target_dir,
        "conditional_retrostar": args.conditional_target_dir,
    }
    details: dict[str, dict[str, dict[str, float]]] = {}
    for name, directory in target_dirs.items():
        details[name] = {}
        for target_id in ids:
            path = directory / f"{target_id}.json"
            if not path.is_file():
                raise FileNotFoundError(path)
            details[name][target_id] = detail_cost(path, name)

    overlap = load(args.overlap_audit)
    seen_ids = {
        str(row["target_id"])
        for row in overlap["overlap"]["all_project_data"]["development_50"][
            "examples"
        ]
    }
    strata = {
        "overall": ids,
        "exact_product_unseen": [target_id for target_id in ids if target_id not in seen_ids],
        "exact_product_seen": [target_id for target_id in ids if target_id in seen_ids],
    }

    selected: dict[str, dict[str, Any]] = {}
    weighted_then_global_attempts: list[str] = []
    conditional_attempts: list[str] = []
    for target_id in ids:
        if solved(targets["weighted_astar"][target_id]):
            selected[target_id] = {
                **targets["weighted_astar"][target_id],
                "selected_stage": "weighted_astar",
            }
            continue
        weighted_then_global_attempts.append(target_id)
        if solved(targets["global_retrostar"][target_id]):
            selected[target_id] = {
                **targets["global_retrostar"][target_id],
                "selected_stage": "global_retrostar",
            }
            continue
        conditional_attempts.append(target_id)
        selected[target_id] = {
            **targets["conditional_retrostar"][target_id],
            "selected_stage": (
                "conditional_retrostar"
                if solved(targets["conditional_retrostar"][target_id])
                else None
            ),
        }

    stage_costs = {
        "weighted_astar_all": {
            "requests": sum(details["weighted_astar"][target_id]["requests"] for target_id in ids),
            "elapsed_seconds": sum(
                details["weighted_astar"][target_id]["elapsed_seconds"] for target_id in ids
            ),
        },
        "global_retrostar_fallback": {
            "requests": sum(
                details["global_retrostar"][target_id]["requests"]
                for target_id in weighted_then_global_attempts
            ),
            "elapsed_seconds": sum(
                details["global_retrostar"][target_id]["elapsed_seconds"]
                for target_id in weighted_then_global_attempts
            ),
        },
        "conditional_retrostar_fallback": {
            "requests": sum(
                details["conditional_retrostar"][target_id]["requests"]
                for target_id in conditional_attempts
            ),
            "elapsed_seconds": sum(
                details["conditional_retrostar"][target_id]["elapsed_seconds"]
                for target_id in conditional_attempts
            ),
        },
    }
    cascade_requests = sum(value["requests"] for value in stage_costs.values())
    cascade_elapsed = sum(value["elapsed_seconds"] for value in stage_costs.values())

    global_failures = [
        target_id for target_id in ids if not solved(targets["global_retrostar"][target_id])
    ]
    global_conditional_requests = sum(
        details["global_retrostar"][target_id]["requests"] for target_id in ids
    ) + sum(
        details["conditional_retrostar"][target_id]["requests"]
        for target_id in global_failures
    )
    global_conditional_elapsed = sum(
        details["global_retrostar"][target_id]["elapsed_seconds"] for target_id in ids
    ) + sum(
        details["conditional_retrostar"][target_id]["elapsed_seconds"]
        for target_id in global_failures
    )

    by_stratum: dict[str, Any] = {}
    for name, stratum_ids in strata.items():
        weighted_ids = {
            target_id for target_id in stratum_ids if solved(targets["weighted_astar"][target_id])
        }
        global_ids = {
            target_id for target_id in stratum_ids if solved(targets["global_retrostar"][target_id])
        }
        cascade_ids = {
            target_id for target_id in stratum_ids if solved(selected[target_id])
        }
        rescued = sorted(cascade_ids - global_ids)
        by_stratum[name] = {
            "weighted_vs_global_retrostar": paired(
                stratum_ids,
                targets["weighted_astar"],
                targets["global_retrostar"],
            ),
            "cascade": {
                "records": len(stratum_ids),
                "weighted_success": len(weighted_ids),
                "global_retrostar_success": len(global_ids),
                "cascade_success": len(cascade_ids),
                "cascade_rate": len(cascade_ids) / len(stratum_ids) if stratum_ids else 0.0,
                "rescued_over_global_target_ids": rescued,
                "remaining_failure_target_ids": sorted(set(stratum_ids) - cascade_ids),
                "exact_mcnemar_p_vs_global": exact_mcnemar(0, len(rescued)),
            },
        }

    result = {
        "schema": "dgta-paroutes-search-cascade-summary-v1",
        "claim_policy": "PAROUTES_DEVELOPMENT_PILOT_ONLY",
        "policy": (
            "Run global-softmax AND-state Weighted A* first. On failure, run "
            "global-softmax Retro*-0. On another failure, run branch-conditional-max "
            "Retro*-0. Every stage has the same 100-request and 300-second cap."
        ),
        "inputs": {
            name: {"path": str(path), "sha256": sha256_file(path)}
            for name, path in summary_paths.items()
        },
        "validated_shared_assets": {
            key: weighted_config.get(key)
            for key in ("targets_sha256", "stock_sha256", "manifest_fingerprint")
        },
        "budget": {
            "requests_per_stage": int(weighted_config["max_expansion_requests"]),
            "seconds_per_stage": float(weighted_config["time_limit_seconds"]),
            "weighted_request_definition": weighted_config.get("budget_definition"),
        },
        "stage_attempts": {
            "weighted_astar": ids,
            "global_retrostar": weighted_then_global_attempts,
            "conditional_retrostar": conditional_attempts,
        },
        "by_stratum": by_stratum,
        "cost": {
            "three_stage": {
                "stages": stage_costs,
                "total_requests": cascade_requests,
                "total_elapsed_seconds": cascade_elapsed,
            },
            "global_then_conditional_reference": {
                "total_requests": global_conditional_requests,
                "total_elapsed_seconds": global_conditional_elapsed,
            },
            "three_stage_reduction_vs_global_then_conditional": {
                "request_reduction": relative_reduction(
                    cascade_requests, global_conditional_requests
                ),
                "elapsed_reduction": relative_reduction(
                    cascade_elapsed, global_conditional_elapsed
                ),
            },
            "warning": (
                "Logical request counts are the primary efficiency comparison. Elapsed "
                "time is descriptive because runs used separate persistent caches."
            ),
        },
        "targets": [
            {"target_id": target_id, **selected[target_id]} for target_id in ids
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
