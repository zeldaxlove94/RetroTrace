#!/usr/bin/env python3
"""Pair MEEA*-style with frozen MCTS, Weighted A*, and cascade outcomes."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Callable


MEEA_SCHEMA = "dgta-meea-shared-heuristic-confirmatory500-combined-v1"
MCTS_SCHEMA = "dgta-syntheseus-mcts-confirmatory500-combined-v1"
CASCADE_SCHEMA = "dgta-paroutes-simplified-cascade-comparison-v1"
LOCK_SCHEMA = "dgta-paroutes-simplified-policy-confirm-manifest-v1"
OUTPUT_SCHEMA = "dgta-meea-confirmatory500-paired-comparison-v1"
CLAIM_POLICY = "POST_HOC_PAIRED_MEEA_BASELINE_ON_FIXED_CONFIRMATORY500"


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
    both_ids: list[str] = []
    first_only_ids: list[str] = []
    second_only_ids: list[str] = []
    neither_ids: list[str] = []
    for target_id in target_ids:
        first_value, second_value = first(target_id), second(target_id)
        if first_value and second_value:
            both_ids.append(target_id)
        elif first_value:
            first_only_ids.append(target_id)
        elif second_value:
            second_only_ids.append(target_id)
        else:
            neither_ids.append(target_id)
    return {
        "both_success": len(both_ids),
        "first_only": len(first_only_ids),
        "second_only": len(second_only_ids),
        "neither_success": len(neither_ids),
        "paired_exact_mcnemar_p": exact_mcnemar(
            len(first_only_ids), len(second_only_ids)
        ),
        "first_only_target_ids": first_only_ids,
        "second_only_target_ids": second_only_ids,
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
    parser.add_argument("--meea-summary", type=Path, required=True)
    parser.add_argument("--mcts-summary", type=Path, required=True)
    parser.add_argument("--cascade-comparison", type=Path, required=True)
    parser.add_argument("--lock-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    meea = read_json(args.meea_summary)
    mcts = read_json(args.mcts_summary)
    cascade = read_json(args.cascade_comparison)
    lock = read_json(args.lock_manifest)
    require_equal("MEEA schema", meea.get("schema"), MEEA_SCHEMA)
    require_equal("MCTS schema", mcts.get("schema"), MCTS_SCHEMA)
    require_equal("cascade schema", cascade.get("schema"), CASCADE_SCHEMA)
    require_equal("lock schema", lock.get("schema"), LOCK_SCHEMA)
    for name, document in (("MEEA", meea), ("MCTS", mcts), ("cascade", cascade)):
        require_equal(f"{name} records", int(document.get("records", 0)), 500)
    require_equal(
        "MEEA claim policy",
        meea.get("claim_policy"),
        "POST_HOC_PAIRED_MEEA_BASELINE_ON_FIXED_CONFIRMATORY500",
    )
    config = meea["run_config"]
    require_equal("MEEA algorithm", config.get("algorithm"), "MEEA*-style shared-heuristic")
    require_equal("MEEA reproduction claim", config.get("reproduction_claim"), "controlled adaptation; not MEEA*-PC")
    require_equal("MEEA simulations", int(config["simulations"]), 100)
    require_equal("MEEA cpuct", float(config["cpuct"]), 4.0)
    require_equal("MEEA requests", int(config["max_expansion_requests"]), 100)
    require_equal("MEEA time", float(config["time_limit_seconds"]), 300.0)
    require_equal("MEEA probabilities", config["probability_mode"], "branch_balanced")
    require_equal("MEEA ranking", config["ranking_mode"], "generator_score")
    require_equal("lock target hash", lock["assets"]["targets"]["sha256"], meea["sources"]["targets"]["sha256"])
    require_equal("MCTS stock", mcts["run_config"]["stock_sha256"], config["stock_sha256"])
    require_equal("MCTS model", mcts["run_config"]["manifest_fingerprint"], config["manifest_fingerprint"])
    require_equal("MCTS probabilities", mcts["run_config"]["probability_mode"], config["probability_mode"])
    require_equal("MCTS ranking", mcts["run_config"]["ranking_mode"], config["ranking_mode"])

    meea_rows = list(meea["targets"])
    mcts_rows = list(mcts["targets"])
    cascade_rows = list(cascade["targets"])
    meea_ids = [str(row["target_id"]) for row in meea_rows]
    require_equal("MCTS target order", [str(row["target_id"]) for row in mcts_rows], meea_ids)
    require_equal("cascade target order", [str(row["target_id"]) for row in cascade_rows], meea_ids)
    require_equal("unique target IDs", len(set(meea_ids)), 500)

    meea_by_id = {str(row["target_id"]): row for row in meea_rows}
    mcts_by_id = {str(row["target_id"]): row for row in mcts_rows}
    cascade_by_id = {str(row["target_id"]): row for row in cascade_rows}
    meea_success = lambda target_id: bool(meea_by_id[target_id]["stock_connected"])
    mcts_success = lambda target_id: bool(mcts_by_id[target_id]["success"])
    stage1_success = lambda target_id: (
        int(cascade_by_id[target_id]["simplified_generator_balanced"]["selected_stage"] or 0) == 1
    )
    cascade_success = lambda target_id: bool(
        cascade_by_id[target_id]["simplified_generator_balanced"]["success"]
    )
    success_functions = {
        "meea_shared_heuristic": meea_success,
        "mcts_first_solution": mcts_success,
        "simplified_weighted_astar_stage1": stage1_success,
        "simplified_three_stage_cascade": cascade_success,
    }
    successes = {
        name: sum(function(target_id) for target_id in meea_ids)
        for name, function in success_functions.items()
    }
    require_equal("MEEA successes", successes["meea_shared_heuristic"], int(meea["counts"]["stock_connected_route"]))
    require_equal("MCTS successes", successes["mcts_first_solution"], int(mcts["counts"]["search_success"]))
    require_equal("Stage-1 successes", successes["simplified_weighted_astar_stage1"], 398)
    require_equal("cascade successes", successes["simplified_three_stage_cascade"], 444)

    meea_requests = sum(int(row["expansion_requests"]) for row in meea_rows)
    mcts_requests = sum(int(row["syntheseus_model_calls"]) for row in mcts_rows)
    stage1_requests = sum(
        int(row["simplified_generator_balanced"]["stage_requests"]["stage_1"])
        for row in cascade_rows
    )
    cascade_requests = sum(
        int(row["simplified_generator_balanced"]["expansion_requests"])
        for row in cascade_rows
    )
    require_equal("MEEA request total", meea_requests, int(meea["totals"]["expansion_requests"]))
    require_equal("MEEA request violations", sum(int(row["expansion_requests"]) > 100 for row in meea_rows), 0)
    methods = {}
    request_totals = {
        "meea_shared_heuristic": meea_requests,
        "mcts_first_solution": mcts_requests,
        "simplified_weighted_astar_stage1": stage1_requests,
        "simplified_three_stage_cascade": cascade_requests,
    }
    for name, count in successes.items():
        methods[name] = {
            "successes": count,
            "success_rate": count / 500,
            "wilson_95": wilson(count, 500),
            "requests": request_totals[name],
            "mean_requests": request_totals[name] / 500,
        }
    methods["meea_shared_heuristic"].update(
        {
            "mean_elapsed_seconds": float(meea["means"]["elapsed_seconds"]),
            "mean_success_route_reactions": meea["means"]["route_reactions"],
            "lookahead_simulations": int(meea["totals"]["lookahead_simulations"]),
        }
    )
    methods["mcts_first_solution"]["mean_elapsed_seconds"] = float(
        mcts["means"]["elapsed_seconds"]
    )

    pairwise = {}
    for other in (
        "mcts_first_solution",
        "simplified_weighted_astar_stage1",
        "simplified_three_stage_cascade",
    ):
        row = paired_counts(
            meea_ids, meea_success, success_functions[other]
        )
        row["absolute_success_rate_difference_meea_minus_other"] = (
            successes["meea_shared_heuristic"] - successes[other]
        ) / 500
        pairwise[f"meea_vs_{other}"] = row

    output = {
        "schema": OUTPUT_SCHEMA,
        "claim_policy": CLAIM_POLICY,
        "records": 500,
        "sources": {
            "meea_summary": {"path": str(args.meea_summary), "sha256": sha256_file(args.meea_summary)},
            "mcts_summary": {"path": str(args.mcts_summary), "sha256": sha256_file(args.mcts_summary)},
            "cascade_comparison": {"path": str(args.cascade_comparison), "sha256": sha256_file(args.cascade_comparison)},
            "lock_manifest": {"path": str(args.lock_manifest), "sha256": sha256_file(args.lock_manifest)},
        },
        "methods": methods,
        "pairwise": pairwise,
        "meea_budget_audit": {
            "targets_over_100_requests": 0,
            "time_limit_terminations": int(meea["terminations"].get("time_limit", 0)),
            "expansion_limit_terminations": int(meea["terminations"].get("expansion_limit", 0)),
            "logical_requests_include_persistent_cache_hits": True,
        },
        "interpretation": {
            "cohort": "Retrospective paired baseline on the pre-existing fixed Phase-19 Confirmatory-500 cohort.",
            "scope": "Same targets, stock, DGTA Dual-5+5 generator-balanced one-step policy, and nominal 100-request/300-second budget.",
            "reproduction_boundary": "Controlled MEEA*-style shared-heuristic adaptation; not a reproduction of MEEA*-PC.",
        },
    }
    atomic_json(args.output, output)
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
