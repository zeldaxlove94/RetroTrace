#!/usr/bin/env python3
"""Summarize a deterministic primary-search then fallback-search cascade."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def target_map(summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row["target_id"]): row for row in summary["targets"]}


def exact_mcnemar(only_a: int, only_b: int) -> float:
    n = only_a + only_b
    if n == 0:
        return 1.0
    lower = min(only_a, only_b)
    tail = sum(math.comb(n, k) for k in range(lower + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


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
    primary = target_map(primary_summary)
    fallback = target_map(fallback_summary)
    ids = list(primary)
    if set(primary) != set(fallback):
        raise RuntimeError("Primary and fallback summaries contain different targets")

    primary_config = primary_summary["run_config"]
    fallback_config = fallback_summary["run_config"]
    if primary_config.get("branch_mode") != "dual":
        raise RuntimeError("Primary summary must use branch_mode=dual")
    if fallback_config.get("branch_mode") != "edit":
        raise RuntimeError("Fallback summary must use branch_mode=edit")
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
        "runner_sha256",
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
    primary_failures = [target_id for target_id in ids if not primary[target_id]["success"]]
    effective = {}
    fallback_calls = 0
    fallback_elapsed = 0.0
    fallback_dgta_calls = 0
    fallback_cache_hits = 0
    for target_id in ids:
        if primary[target_id]["success"]:
            effective[target_id] = {
                **primary[target_id],
                "selected_mode": "dual",
                "fallback_attempted": False,
            }
            continue
        path = args.fallback_target_dir / f"{target_id}.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        detail = load(path)
        result = detail["result"]
        fallback_calls += int(result.get("syntheseus_model_calls") or 0)
        fallback_elapsed += float(result.get("elapsed_seconds") or 0.0)
        fallback_dgta_calls += int(result.get("dgta_model_calls") or 0)
        fallback_cache_hits += int(result.get("dgta_persistent_cache_hits") or 0)
        effective[target_id] = {
            **fallback[target_id],
            "selected_mode": "edit" if fallback[target_id]["success"] else None,
            "fallback_attempted": True,
        }

    strata = {
        "overall": ids,
        "exact_product_unseen": [target_id for target_id in ids if target_id not in seen_ids],
        "exact_product_seen": [target_id for target_id in ids if target_id in seen_ids],
    }
    stratified = {}
    for name, stratum_ids in strata.items():
        primary_success = sum(primary[target_id]["success"] for target_id in stratum_ids)
        cascade_success = sum(effective[target_id]["success"] for target_id in stratum_ids)
        rescued = [
            target_id
            for target_id in stratum_ids
            if not primary[target_id]["success"] and effective[target_id]["success"]
        ]
        lost = [
            target_id
            for target_id in stratum_ids
            if primary[target_id]["success"] and not effective[target_id]["success"]
        ]
        stratified[name] = {
            "records": len(stratum_ids),
            "primary_success": primary_success,
            "primary_rate": primary_success / len(stratum_ids) if stratum_ids else 0.0,
            "cascade_success": cascade_success,
            "cascade_rate": cascade_success / len(stratum_ids) if stratum_ids else 0.0,
            "absolute_improvement": (
                (cascade_success - primary_success) / len(stratum_ids)
                if stratum_ids
                else 0.0
            ),
            "rescued_target_ids": rescued,
            "lost_target_ids": lost,
            "exact_mcnemar_p": exact_mcnemar(len(rescued), len(lost)),
        }

    result = {
        "schema": "dgta-paroutes-conditional-fallback-summary-v1",
        "claim_policy": "PAROUTES_DEVELOPMENT_PILOT_ONLY",
        "policy": (
            "Run Dual Retro*-0 with the fixed budget. Only when it returns no "
            "stock-connected route, run Edit-only Retro*-0 with the same budget."
        ),
        "validated_shared_config": {
            key: primary_config.get(key) for key in shared_keys
        },
        "fallback_attempted_target_ids": primary_failures,
        "by_stratum": stratified,
        "cost": {
            "primary_syntheseus_model_calls": int(
                primary_summary["totals"]["syntheseus_model_calls"]
            ),
            "additional_fallback_model_calls": fallback_calls,
            "relative_call_overhead": fallback_calls
            / int(primary_summary["totals"]["syntheseus_model_calls"]),
            "primary_elapsed_seconds": float(
                primary_summary["totals"]["elapsed_seconds"]
            ),
            "additional_fallback_elapsed_seconds": fallback_elapsed,
            "relative_elapsed_overhead": fallback_elapsed
            / float(primary_summary["totals"]["elapsed_seconds"]),
            "additional_fallback_dgta_model_calls": fallback_dgta_calls,
            "additional_fallback_persistent_cache_hits": fallback_cache_hits,
            "warning": (
                "Elapsed time reflects development shared caches and is descriptive, "
                "not a controlled runtime comparison."
            ),
        },
        "targets": [
            {"target_id": target_id, **effective[target_id]} for target_id in ids
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
