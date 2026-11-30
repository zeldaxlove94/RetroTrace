#!/usr/bin/env python3
"""Create a paired three-way comparison of PaRoutes branch-mode pilots."""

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
    discordant = only_a + only_b
    if discordant == 0:
        return 1.0
    lower = min(only_a, only_b)
    tail = sum(math.comb(discordant, k) for k in range(lower + 1)) / (
        2**discordant
    )
    return min(1.0, 2.0 * tail)


def paired(
    ids: list[str],
    a: dict[str, dict[str, Any]],
    b: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    both = [target_id for target_id in ids if a[target_id]["success"] and b[target_id]["success"]]
    only_a = [target_id for target_id in ids if a[target_id]["success"] and not b[target_id]["success"]]
    only_b = [target_id for target_id in ids if b[target_id]["success"] and not a[target_id]["success"]]
    neither = [target_id for target_id in ids if not a[target_id]["success"] and not b[target_id]["success"]]
    return {
        "records": len(ids),
        "both": len(both),
        "only_a": len(only_a),
        "only_b": len(only_b),
        "neither": len(neither),
        "absolute_rate_difference_a_minus_b": (
            (len(only_a) - len(only_b)) / len(ids) if ids else 0.0
        ),
        "exact_mcnemar_p": exact_mcnemar(len(only_a), len(only_b)),
        "only_a_target_ids": only_a,
        "only_b_target_ids": only_b,
        "neither_target_ids": neither,
    }


def mode_metrics(
    ids: list[str], rows: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    success_ids = [target_id for target_id in ids if rows[target_id]["success"]]
    connected_ids = [
        target_id for target_id in ids if rows[target_id]["stock_connected"]
    ]
    return {
        "records": len(ids),
        "success": len(success_ids),
        "success_rate": len(success_ids) / len(ids) if ids else 0.0,
        "stock_connected": len(connected_ids),
        "success_target_ids": success_ids,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dual", type=Path, required=True)
    parser.add_argument("--product", type=Path, required=True)
    parser.add_argument("--edit", type=Path, required=True)
    parser.add_argument("--overlap-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summaries = {
        "dual": load(args.dual),
        "product": load(args.product),
        "edit": load(args.edit),
    }
    expected_modes = {"dual": "dual", "product": "product", "edit": "edit"}
    for name, expected in expected_modes.items():
        actual = summaries[name]["run_config"].get("branch_mode")
        if actual != expected:
            raise RuntimeError(f"Expected {name} branch_mode={expected}, found {actual}")

    reference = summaries["dual"]["run_config"]
    comparison_keys = (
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
    for name, summary in summaries.items():
        config = summary["run_config"]
        mismatches = {
            key: {"dual": reference.get(key), name: config.get(key)}
            for key in comparison_keys
            if config.get(key) != reference.get(key)
        }
        if mismatches:
            raise RuntimeError(f"Run configuration mismatch for {name}: {mismatches}")

    rows = {name: target_map(summary) for name, summary in summaries.items()}
    ids = list(rows["dual"])
    for name, values in rows.items():
        if set(values) != set(ids):
            raise RuntimeError(f"Target mismatch for {name}")

    overlap = load(args.overlap_audit)
    seen_ids = {
        str(row["target_id"])
        for row in overlap["overlap"]["all_project_data"]["development_50"][
            "examples"
        ]
    }
    if not seen_ids <= set(ids):
        raise RuntimeError("Overlap audit contains targets absent from pilot summaries")
    strata = {
        "overall": ids,
        "exact_product_unseen": [target_id for target_id in ids if target_id not in seen_ids],
        "exact_product_seen": [target_id for target_id in ids if target_id in seen_ids],
    }

    by_stratum = {}
    for stratum, stratum_ids in strata.items():
        by_stratum[stratum] = {
            "modes": {
                name: mode_metrics(stratum_ids, values)
                for name, values in rows.items()
            },
            "paired": {
                "dual_vs_product": paired(
                    stratum_ids, rows["dual"], rows["product"]
                ),
                "dual_vs_edit": paired(stratum_ids, rows["dual"], rows["edit"]),
                "product_vs_edit": paired(
                    stratum_ids, rows["product"], rows["edit"]
                ),
            },
        }

    success_sets = {
        name: {target_id for target_id in ids if values[target_id]["success"]}
        for name, values in rows.items()
    }
    single_union = success_sets["product"] | success_sets["edit"]
    all_union = single_union | success_sets["dual"]
    result = {
        "schema": "dgta-paroutes-branch-mode-comparison-v1",
        "claim_policy": "PAROUTES_DEVELOPMENT_PILOT_ONLY",
        "validated_shared_config": {
            key: reference.get(key) for key in comparison_keys
        },
        "exact_product_seen_target_ids": sorted(seen_ids),
        "by_stratum": by_stratum,
        "coverage": {
            "product_or_edit": {
                "success": len(single_union),
                "rate": len(single_union) / len(ids),
                "target_ids": sorted(single_union),
            },
            "any_mode": {
                "success": len(all_union),
                "rate": len(all_union) / len(ids),
                "target_ids": sorted(all_union),
            },
            "common_failures": sorted(set(ids) - all_union),
            "dual_synergy_over_both_single_modes": sorted(
                success_sets["dual"] - single_union
            ),
            "edit_only_recoveries_missed_by_dual": sorted(
                success_sets["edit"] - success_sets["dual"]
            ),
        },
        "interpretation": {
            "dual_vs_product": (
                "Measures the incremental route coverage of adding the Edit-conditioned "
                "candidate branch while keeping the frozen DGTA features and reranker."
            ),
            "dual_vs_edit": (
                "Measures the incremental route coverage of adding Product-only "
                "candidates to the Edit-conditioned branch."
            ),
            "scope": (
                "Development-set evidence only. Route costs across modes are not "
                "directly comparable because each mode renormalizes candidate probabilities."
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
