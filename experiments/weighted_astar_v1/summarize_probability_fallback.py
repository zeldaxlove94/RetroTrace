#!/usr/bin/env python3
"""Compare two probability modes and summarize a primary-to-fallback cascade."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def rows(summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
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
    parser.add_argument("--primary-summary", type=Path, required=True)
    parser.add_argument("--fallback-summary", type=Path, required=True)
    parser.add_argument("--fallback-target-dir", type=Path, required=True)
    parser.add_argument("--overlap-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    primary_summary = load(args.primary_summary)
    fallback_summary = load(args.fallback_summary)
    primary = rows(primary_summary)
    fallback = rows(fallback_summary)
    target_ids = list(primary)
    if set(primary) != set(fallback):
        raise RuntimeError("Primary and fallback summaries contain different targets")

    primary_config = primary_summary["run_config"]
    fallback_config = fallback_summary["run_config"]
    expected = {
        "primary": (primary_config, "dual", "global_softmax"),
        "fallback": (fallback_config, "dual", "branch_conditional_max"),
    }
    for name, (config, branch_mode, probability_mode) in expected.items():
        if config.get("branch_mode") != branch_mode:
            raise RuntimeError(f"{name} must use branch_mode={branch_mode}")
        if config.get("probability_mode", "global_softmax") != probability_mode:
            raise RuntimeError(f"{name} must use probability_mode={probability_mode}")

    shared_keys = (
        "algorithm",
        "value_function",
        "reaction_cost",
        "model_call_limit",
        "time_limit_seconds",
        "seed",
        "max_targets",
        "targets_sha256",
        "stock_sha256",
        "manifest_fingerprint",
    )
    mismatches = {
        key: {"primary": primary_config.get(key), "fallback": fallback_config.get(key)}
        for key in shared_keys
        if primary_config.get(key) != fallback_config.get(key)
    }
    if mismatches:
        raise RuntimeError(f"Run configuration mismatch: {mismatches}")

    overlap = load(args.overlap_audit)
    seen_ids = {
        str(row["target_id"])
        for row in overlap["overlap"]["all_project_data"]["development_50"][
            "examples"
        ]
    }
    if not seen_ids <= set(target_ids):
        raise RuntimeError("Overlap audit contains targets absent from summaries")

    primary_failures = [
        target_id for target_id in target_ids if not solved(primary[target_id])
    ]
    effective: dict[str, dict[str, Any]] = {}
    extra_calls = 0
    extra_elapsed = 0.0
    extra_dgta_calls = 0
    extra_cache_hits = 0
    for target_id in target_ids:
        if solved(primary[target_id]):
            effective[target_id] = {
                **primary[target_id],
                "selected_mode": "global_softmax",
                "fallback_attempted": False,
            }
            continue
        detail_path = args.fallback_target_dir / f"{target_id}.json"
        if not detail_path.is_file():
            raise FileNotFoundError(detail_path)
        detail = load(detail_path)["result"]
        extra_calls += int(detail.get("syntheseus_model_calls") or 0)
        extra_elapsed += float(detail.get("elapsed_seconds") or 0.0)
        extra_dgta_calls += int(detail.get("dgta_model_calls") or 0)
        extra_cache_hits += int(detail.get("dgta_persistent_cache_hits") or 0)
        effective[target_id] = {
            **fallback[target_id],
            "selected_mode": (
                "branch_conditional_max" if solved(fallback[target_id]) else None
            ),
            "fallback_attempted": True,
        }

    strata = {
        "overall": target_ids,
        "exact_product_unseen": [
            target_id for target_id in target_ids if target_id not in seen_ids
        ],
        "exact_product_seen": [
            target_id for target_id in target_ids if target_id in seen_ids
        ],
    }
    by_stratum: dict[str, Any] = {}
    for name, ids in strata.items():
        primary_ids = {target_id for target_id in ids if solved(primary[target_id])}
        fallback_ids = {target_id for target_id in ids if solved(fallback[target_id])}
        cascade_ids = {target_id for target_id in ids if solved(effective[target_id])}
        only_primary = sorted(primary_ids - fallback_ids)
        only_fallback = sorted(fallback_ids - primary_ids)
        neither = sorted(set(ids) - (primary_ids | fallback_ids))
        rescued = sorted(cascade_ids - primary_ids)
        common = sorted(primary_ids & fallback_ids)
        route_differences = [
            float(fallback[target_id]["reaction_count"])
            - float(primary[target_id]["reaction_count"])
            for target_id in common
            if primary[target_id].get("reaction_count") is not None
            and fallback[target_id].get("reaction_count") is not None
        ]
        by_stratum[name] = {
            "records": len(ids),
            "primary": {
                "success": len(primary_ids),
                "rate": len(primary_ids) / len(ids) if ids else 0.0,
            },
            "fallback_mode_alone": {
                "success": len(fallback_ids),
                "rate": len(fallback_ids) / len(ids) if ids else 0.0,
            },
            "paired_modes": {
                "both": len(common),
                "only_primary": len(only_primary),
                "only_fallback_mode": len(only_fallback),
                "neither": len(neither),
                "only_primary_target_ids": only_primary,
                "only_fallback_mode_target_ids": only_fallback,
                "neither_target_ids": neither,
                "exact_mcnemar_p": exact_mcnemar(
                    len(only_primary), len(only_fallback)
                ),
            },
            "cascade": {
                "success": len(cascade_ids),
                "rate": len(cascade_ids) / len(ids) if ids else 0.0,
                "absolute_improvement_over_primary": (
                    (len(cascade_ids) - len(primary_ids)) / len(ids) if ids else 0.0
                ),
                "rescued_target_ids": rescued,
                "remaining_failure_target_ids": sorted(set(ids) - cascade_ids),
                "exact_mcnemar_p_vs_primary": exact_mcnemar(0, len(rescued)),
            },
            "common_success_route_length": {
                "records": len(route_differences),
                "fallback_shorter": sum(value < 0 for value in route_differences),
                "equal": sum(value == 0 for value in route_differences),
                "fallback_longer": sum(value > 0 for value in route_differences),
                "mean_fallback_minus_primary_reactions": mean(route_differences),
            },
        }

    primary_calls = int(primary_summary["totals"]["syntheseus_model_calls"])
    primary_elapsed = float(primary_summary["totals"]["elapsed_seconds"])
    output = {
        "schema": "dgta-paroutes-probability-fallback-summary-v1",
        "claim_policy": "PAROUTES_DEVELOPMENT_PILOT_ONLY",
        "policy": (
            "Run Dual Retro*-0 with global-softmax costs. Only when it finds no "
            "stock-connected route, run Dual Retro*-0 with branch-conditional-max "
            "costs under the same per-search budget."
        ),
        "validated_shared_config": {
            key: primary_config.get(key) for key in shared_keys
        },
        "mode_specific_config": {
            "primary": {
                "probability_mode": primary_config.get(
                    "probability_mode", "global_softmax"
                ),
                "runner_sha256": primary_config.get("runner_sha256"),
                "cache_namespace": primary_config.get("cache_namespace"),
            },
            "fallback": {
                "probability_mode": fallback_config.get("probability_mode"),
                "runner_sha256": fallback_config.get("runner_sha256"),
                "cache_namespace": fallback_config.get("cache_namespace"),
            },
        },
        "fallback_attempted_target_ids": primary_failures,
        "by_stratum": by_stratum,
        "cost": {
            "primary_syntheseus_model_calls": primary_calls,
            "additional_fallback_model_calls": extra_calls,
            "relative_call_overhead": extra_calls / primary_calls,
            "primary_elapsed_seconds": primary_elapsed,
            "additional_fallback_elapsed_seconds": extra_elapsed,
            "relative_elapsed_overhead": extra_elapsed / primary_elapsed,
            "additional_fallback_dgta_model_calls": extra_dgta_calls,
            "additional_fallback_persistent_cache_hits": extra_cache_hits,
            "warning": (
                "Elapsed time is descriptive. Route policy costs are not comparable "
                "across these probability modes."
            ),
        },
        "targets": [
            {"target_id": target_id, **effective[target_id]}
            for target_id in target_ids
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
