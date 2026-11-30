#!/usr/bin/env python3
"""Freeze, combine, and compare the final-policy Retro*-0 Confirmatory-500 baseline."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any


SOURCE_SCHEMA = "dgta-paroutes-simplified-policy-confirm-manifest-v1"
MANIFEST_SCHEMA = "dgta-retrostar-confirmatory500-protocol-v1"
RAW_SCHEMA = "dgta-syntheseus-retrostar-pilot-summary-v1"
COMBINED_SCHEMA = "dgta-retrostar-confirmatory500-combined-v1"
COMPARISON_SCHEMA = "dgta-retrostar-confirmatory500-paired-comparison-v1"
CASCADE_SCHEMA = "dgta-paroutes-simplified-cascade-comparison-v1"
CLAIM_POLICY = "POST_HOC_PAIRED_RETROSTAR_BASELINE_ON_FIXED_CONFIRMATORY500"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def require_equal(label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise RuntimeError(f"{label} mismatch: actual={actual!r}, expected={expected!r}")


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


def generation_config() -> dict[str, Any]:
    return {
        "atom_threshold": 0.85,
        "candidates_per_branch": 5,
        "num_beams": 5,
        "max_input_length": 1024,
        "max_new_tokens": 256,
        "decoding": "deterministic_beam_search",
        "branch_mode": "dual",
        "probability_mode": "branch_balanced",
        "ranking_mode": "generator_score",
        "branch_prior": {"edit": 0.5, "product": 0.5},
        "probability_interpretation": (
            "equal_branch_mixture_of_generator_sequence_score_softmaxes"
        ),
    }


def expected_cache_namespace(model_fingerprint: str) -> str:
    return stable_hash(
        {
            "manifest_fingerprint": model_fingerprint,
            "generation": generation_config(),
        }
    )


def validate_software(manifest: dict[str, Any], repo_root: Path) -> None:
    mismatches = {}
    for relative, frozen in manifest["software"]["code"].items():
        path = repo_root / relative
        actual = sha256_file(path) if path.is_file() else None
        if actual != frozen["sha256"]:
            mismatches[relative] = {"actual": actual, "locked": frozen["sha256"]}
    if mismatches:
        raise RuntimeError(f"Frozen software mismatch: {mismatches}")


def command_freeze(args: argparse.Namespace) -> None:
    source = read_json(args.source_manifest)
    require_equal("source manifest schema", source.get("schema"), SOURCE_SCHEMA)
    rows = read_jsonl(args.targets)
    require_equal("target records", len(rows), 500)
    ids = [str(row["target_id"]) for row in rows]
    require_equal("unique target IDs", len(set(ids)), 500)
    require_equal(
        "source target hash",
        source["assets"]["targets"]["sha256"],
        sha256_file(args.targets),
    )
    require_equal(
        "source stock hash",
        source["assets"]["stock"]["sha256"],
        sha256_file(args.stock),
    )
    require_equal(
        "source model-manifest hash",
        source["assets"]["model_manifest"]["sha256"],
        sha256_file(args.model_manifest),
    )
    model = read_json(args.model_manifest)
    require_equal(
        "source model fingerprint",
        source["assets"]["model_manifest"]["fingerprint"],
        model["fingerprint"],
    )
    repo_root = args.repo_root.resolve()
    code_relpaths = [
        "experiments/weighted_astar_v1/ranking_policies.py",
        "experiments/weighted_astar_v1/single_step_expander.py",
        "experiments/weighted_astar_v1/syntheseus_adapter.py",
        "experiments/weighted_astar_v1/run_syntheseus_retrostar_smoke.py",
        "experiments/weighted_astar_v1/run_syntheseus_retrostar_pilot.py",
        "experiments/weighted_astar_v1/retrostar_confirm500_protocol.py",
        "experiments/weighted_astar_v1/run_retrostar_confirm500_shard.sh",
        "experiments/weighted_astar_v1/combine_retrostar_confirm500.sh",
    ]
    code = {}
    for relative in code_relpaths:
        path = repo_root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        code[relative] = {"path": str(path), "sha256": sha256_file(path)}
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "claim_policy": CLAIM_POLICY,
        "purpose": (
            "Post-hoc paired single-stage Retro*-0 baseline using the already "
            "frozen Confirmatory-500 cohort and final generator-balanced policy."
        ),
        "selection": {
            "records": 500,
            "source_order_preserved": True,
            "outcomes_or_route_labels_inspected": False,
            "post_hoc_baseline": True,
        },
        "assets": {
            "source_manifest": {
                "path": str(args.source_manifest),
                "sha256": sha256_file(args.source_manifest),
            },
            "targets": {
                "path": str(args.targets),
                "sha256": sha256_file(args.targets),
                "records": 500,
            },
            "stock": {"path": str(args.stock), "sha256": sha256_file(args.stock)},
            "model_manifest": {
                "path": str(args.model_manifest),
                "sha256": sha256_file(args.model_manifest),
                "fingerprint": model["fingerprint"],
            },
        },
        "software": {"code": code},
        "frozen_search": {
            "algorithm": "Syntheseus Retro*-0",
            "value_function": "constant_zero",
            "reaction_cost": "negative_log_policy_probability",
            "stop_condition": "first_stock_connected_solution_or_limit",
            "generation": generation_config(),
            "model_call_limit": 100,
            "time_limit_seconds": 300.0,
            "seed": 42,
            "num_shards": 2,
            "cache_policy": "confirmatory_per_shard_persistent_cache",
            "expected_cache_namespace": expected_cache_namespace(model["fingerprint"]),
        },
        "analysis": {
            "primary_contrast": "Retro*-0 versus simplified Weighted A* Stage 1",
            "statistics": "paired exact McNemar plus Wilson 95% intervals",
            "budget_rule": (
                "Both methods use at most 100 logical single-step requests and "
                "300 seconds per target; cascade results are reported separately."
            ),
        },
    }
    atomic_json(args.output, manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


def validate_raw_summary(
    summary: dict[str, Any],
    manifest: dict[str, Any],
    target_ids: list[str],
    shard_index: int,
) -> None:
    frozen = manifest["frozen_search"]
    assets = manifest["assets"]
    require_equal("raw schema", summary.get("schema"), RAW_SCHEMA)
    require_equal("raw claim policy", summary.get("claim_policy"), CLAIM_POLICY)
    expected_ids = [
        target_id
        for position, target_id in enumerate(target_ids)
        if position % frozen["num_shards"] == shard_index
    ]
    require_equal("raw completed", int(summary["counts"]["completed"]), len(expected_ids))
    require_equal(
        "raw target order",
        [str(row["target_id"]) for row in summary["targets"]],
        expected_ids,
    )
    config = summary["run_config"]
    expected = {
        "claim_policy": CLAIM_POLICY,
        "algorithm": frozen["algorithm"],
        "value_function": frozen["value_function"],
        "reaction_cost": frozen["reaction_cost"],
        "stop_condition": frozen["stop_condition"],
        "model_call_limit": frozen["model_call_limit"],
        "time_limit_seconds": frozen["time_limit_seconds"],
        "seed": frozen["seed"],
        "branch_mode": frozen["generation"]["branch_mode"],
        "probability_mode": frozen["generation"]["probability_mode"],
        "ranking_mode": frozen["generation"]["ranking_mode"],
        "max_targets": len(expected_ids),
        "shard_index": shard_index,
        "num_shards": frozen["num_shards"],
        "targets_sha256": assets["targets"]["sha256"],
        "stock_sha256": assets["stock"]["sha256"],
        "manifest_fingerprint": assets["model_manifest"]["fingerprint"],
        "cache_namespace": frozen["expected_cache_namespace"],
        "cache_policy": frozen["cache_policy"],
    }
    mismatches = {
        key: {"actual": config.get(key), "locked": value}
        for key, value in expected.items()
        if config.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"Raw run configuration mismatch: {mismatches}")
    require_equal("selected target IDs", config["selected_target_ids"], expected_ids)
    require_equal(
        "runner hash",
        config["runner_sha256"],
        manifest["software"]["code"][
            "experiments/weighted_astar_v1/run_syntheseus_retrostar_pilot.py"
        ]["sha256"],
    )
    calls = [int(row["syntheseus_model_calls"]) for row in summary["targets"]]
    if any(value < 0 or value > frozen["model_call_limit"] for value in calls):
        raise RuntimeError(f"Retro*-0 request-budget violation in shard {shard_index}")
    require_equal("request overshoot", int(summary["totals"]["request_limit_overshoot"]), 0)


def wilson(successes: int, records: int, z: float = 1.959963984540054) -> dict[str, float]:
    p = successes / records
    denominator = 1.0 + z * z / records
    center = (p + z * z / (2.0 * records)) / denominator
    half = z * math.sqrt(
        p * (1.0 - p) / records + z * z / (4.0 * records * records)
    ) / denominator
    return {"low": center - half, "high": center + half}


def command_combine(args: argparse.Namespace) -> None:
    manifest = read_json(args.manifest)
    require_equal("protocol schema", manifest.get("schema"), MANIFEST_SCHEMA)
    validate_software(manifest, args.repo_root.resolve())
    assets = manifest["assets"]
    require_equal("target hash", sha256_file(args.targets), assets["targets"]["sha256"])
    target_rows = read_jsonl(args.targets)
    target_ids = [str(row["target_id"]) for row in target_rows]
    require_equal("target records", len(target_ids), 500)
    summaries = [read_json(path) for path in args.summary]
    require_equal("summary files", len(summaries), 2)
    for shard_index, summary in enumerate(summaries):
        validate_raw_summary(summary, manifest, target_ids, shard_index)
    by_id = {}
    sources = []
    for shard_index, (path, summary) in enumerate(zip(args.summary, summaries)):
        sources.append({"path": str(path), "sha256": sha256_file(path), "shard": shard_index})
        for row in summary["targets"]:
            target_id = str(row["target_id"])
            if target_id in by_id:
                raise RuntimeError(f"Duplicate target result: {target_id}")
            by_id[target_id] = {**row, "shard_index": shard_index}
    require_equal("combined target IDs", set(by_id), set(target_ids))
    rows = []
    for target_id in target_ids:
        source = by_id[target_id]
        success = bool(source["stock_connected"])
        if bool(source["success"]) != success:
            raise RuntimeError(f"Search/stock-connected disagreement: {target_id}")
        rows.append(
            {
                "target_id": target_id,
                "success": success,
                "stock_connected": success,
                "syntheseus_model_calls": int(source["syntheseus_model_calls"]),
                "elapsed_seconds": float(source["elapsed_seconds"]),
                "reaction_count": source.get("reaction_count"),
                "shard_index": int(source["shard_index"]),
            }
        )
    successes = sum(row["success"] for row in rows)
    requests = sum(row["syntheseus_model_calls"] for row in rows)
    elapsed = sum(row["elapsed_seconds"] for row in rows)
    route_lengths = [float(row["reaction_count"]) for row in rows if row["success"]]
    output = {
        "schema": COMBINED_SCHEMA,
        "claim_policy": CLAIM_POLICY,
        "records": 500,
        "manifest": {"path": str(args.manifest), "sha256": sha256_file(args.manifest)},
        "sources": sources,
        "run_config": manifest["frozen_search"],
        "counts": {
            "completed": 500,
            "search_success": successes,
            "stock_connected_route": successes,
            "targets_over_request_limit": 0,
        },
        "rates": {"stock_connected_route": successes / 500},
        "wilson_95": wilson(successes, 500),
        "totals": {
            "syntheseus_model_calls": requests,
            "elapsed_seconds": elapsed,
        },
        "means": {
            "syntheseus_model_calls": requests / 500,
            "elapsed_seconds": elapsed / 500,
            "route_reactions": sum(route_lengths) / len(route_lengths) if route_lengths else None,
        },
        "targets": rows,
    }
    atomic_json(args.output, output)
    print(json.dumps(output, indent=2, ensure_ascii=False), flush=True)


def exact_mcnemar(first_only: int, second_only: int) -> float:
    discordant = first_only + second_only
    if discordant == 0:
        return 1.0
    tail = sum(
        math.comb(discordant, k) * (0.5**discordant)
        for k in range(min(first_only, second_only) + 1)
    )
    return min(1.0, 2.0 * tail)


def paired(target_ids: list[str], first, second) -> dict[str, Any]:
    both = first_only = second_only = neither = 0
    for target_id in target_ids:
        a, b = bool(first(target_id)), bool(second(target_id))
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


def command_compare(args: argparse.Namespace) -> None:
    retro = read_json(args.retrostar_summary)
    cascade = read_json(args.cascade_comparison)
    require_equal("Retro*-0 schema", retro.get("schema"), COMBINED_SCHEMA)
    require_equal("cascade schema", cascade.get("schema"), CASCADE_SCHEMA)
    require_equal("Retro*-0 records", int(retro.get("records", 0)), 500)
    require_equal("cascade records", int(cascade.get("records", 0)), 500)
    retro_rows = list(retro["targets"])
    cascade_rows = list(cascade["targets"])
    target_ids = [str(row["target_id"]) for row in retro_rows]
    require_equal(
        "target order",
        [str(row["target_id"]) for row in cascade_rows],
        target_ids,
    )
    retro_by_id = {str(row["target_id"]): row for row in retro_rows}
    cascade_by_id = {str(row["target_id"]): row for row in cascade_rows}
    retro_success = lambda target_id: bool(retro_by_id[target_id]["success"])
    weighted_success = lambda target_id: (
        int(
            cascade_by_id[target_id]["simplified_generator_balanced"][
                "selected_stage"
            ]
            or 0
        )
        == 1
    )
    cascade_success = lambda target_id: bool(
        cascade_by_id[target_id]["simplified_generator_balanced"]["success"]
    )
    successes = {
        "retrostar_zero": sum(retro_success(target_id) for target_id in target_ids),
        "simplified_weighted_astar_stage1": sum(
            weighted_success(target_id) for target_id in target_ids
        ),
        "simplified_three_stage_cascade": sum(
            cascade_success(target_id) for target_id in target_ids
        ),
    }
    require_equal("Weighted A* successes", successes["simplified_weighted_astar_stage1"], 398)
    require_equal("cascade successes", successes["simplified_three_stage_cascade"], 444)
    request_totals = {
        "retrostar_zero": sum(
            int(row["syntheseus_model_calls"]) for row in retro_rows
        ),
        "simplified_weighted_astar_stage1": sum(
            int(
                row["simplified_generator_balanced"]["stage_requests"]["stage_1"]
            )
            for row in cascade_rows
        ),
        "simplified_three_stage_cascade": sum(
            int(row["simplified_generator_balanced"]["expansion_requests"])
            for row in cascade_rows
        ),
    }
    require_equal("Weighted A* requests", request_totals["simplified_weighted_astar_stage1"], 19014)
    require_equal("cascade requests", request_totals["simplified_three_stage_cascade"], 36335)
    methods = {
        name: {
            "successes": count,
            "success_rate": count / 500,
            "wilson_95": wilson(count, 500),
            "requests": request_totals[name],
            "mean_requests": request_totals[name] / 500,
        }
        for name, count in successes.items()
    }
    output = {
        "schema": COMPARISON_SCHEMA,
        "claim_policy": CLAIM_POLICY,
        "records": 500,
        "sources": {
            "retrostar_summary": {
                "path": str(args.retrostar_summary),
                "sha256": sha256_file(args.retrostar_summary),
            },
            "cascade_comparison": {
                "path": str(args.cascade_comparison),
                "sha256": sha256_file(args.cascade_comparison),
            },
        },
        "methods": methods,
        "pairwise": {
            "retrostar_vs_simplified_weighted_astar_stage1": paired(
                target_ids, retro_success, weighted_success
            ),
            "retrostar_vs_simplified_three_stage_cascade": paired(
                target_ids, retro_success, cascade_success
            ),
        },
        "interpretation": {
            "scope": (
                "Same fixed targets, official stock, DGTA Dual-5+5 generator-balanced "
                "single-step policy, and nominal 100-request/300-second budget for "
                "Retro*-0 and Weighted A*."
            ),
            "cascade_boundary": (
                "The three-stage cascade is a coverage extension and is not a "
                "same-budget search comparison."
            ),
        },
    }
    atomic_json(args.output, output)
    print(json.dumps(output, indent=2, ensure_ascii=False), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--source-manifest", type=Path, required=True)
    freeze.add_argument("--targets", type=Path, required=True)
    freeze.add_argument("--stock", type=Path, required=True)
    freeze.add_argument("--model-manifest", type=Path, required=True)
    freeze.add_argument("--repo-root", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    freeze.set_defaults(func=command_freeze)

    combine = subparsers.add_parser("combine")
    combine.add_argument("--manifest", type=Path, required=True)
    combine.add_argument("--targets", type=Path, required=True)
    combine.add_argument("--summary", type=Path, action="append", required=True)
    combine.add_argument("--repo-root", type=Path, required=True)
    combine.add_argument("--output", type=Path, required=True)
    combine.set_defaults(func=command_combine)

    compare = subparsers.add_parser("compare")
    compare.add_argument("--retrostar-summary", type=Path, required=True)
    compare.add_argument("--cascade-comparison", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    compare.set_defaults(func=command_compare)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
