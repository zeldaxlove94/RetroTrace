#!/usr/bin/env python
"""Reconstruct a direct Retro*-0 baseline on the locked Pilot-500 cohort.

The protocol reuses already-computed Retro*-0 outcomes where the target and
configuration are identical, and runs only the complementary missing targets.
It never changes the frozen reaction policy or search parameters.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from locked_fallback_protocol import (
    CLAIM_POLICY,
    canonical_json_bytes,
    frozen_stage_config,
    read_json,
    read_jsonl_with_bytes,
    require_equal,
    sha256_file,
    validate_stage1_summary,
    verify_parent_lock,
    write_frozen,
)


BASELINE_CLAIM = "LOCKED_PAROUTES_N5_DIRECT_RETROSTAR_BASELINE"
EXECUTION_SCHEMA = "dgta-paroutes-locked-fallback-execution-v1"
LOCKED_STAGE_SCHEMA = "dgta-paroutes-locked-fallback-summary-v1"
TOTAL_KEYS = (
    "elapsed_seconds",
    "syntheseus_model_calls",
    "dgta_model_calls",
    "dgta_persistent_cache_hits",
)


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def wilson(successes: int, records: int) -> dict[str, float | None]:
    if records <= 0:
        return {"low": None, "high": None}
    proportion = successes / records
    z = 1.95996398454005
    z2 = z * z
    denominator = 1.0 + z2 / records
    center = (proportion + z2 / (2.0 * records)) / denominator
    half = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / records
            + z2 / (4.0 * records * records)
        )
        / denominator
    )
    return {"low": center - half, "high": center + half}


def exact_mcnemar(only_a: int, only_b: int) -> float:
    discordant = only_a + only_b
    if discordant == 0:
        return 1.0
    tail = sum(
        math.comb(discordant, index) for index in range(min(only_a, only_b) + 1)
    ) / (2**discordant)
    return min(1.0, 2.0 * tail)


def add_protocol_hash(code_hashes: dict[str, Any]) -> None:
    path = Path(__file__).resolve()
    code_hashes["direct_retrostar_baseline_protocol"] = {
        "path": str(path),
        "sha256": sha256_file(path),
    }


def select_locked_rows(
    locked_rows: list[dict[str, Any]],
    locked_lines: list[bytes],
    selected_ids: list[str],
) -> tuple[list[dict[str, Any]], bytes]:
    selected_set = set(selected_ids)
    if len(selected_set) != len(selected_ids):
        raise RuntimeError("Duplicate selected target IDs")
    rows: list[dict[str, Any]] = []
    lines: list[bytes] = []
    for row, line in zip(locked_rows, locked_lines):
        if str(row["target_id"]) in selected_set:
            rows.append(row)
            lines.append(line)
    require_equal("selected target count", len(rows), len(selected_ids))
    require_equal(
        "selected source order", [str(row["target_id"]) for row in rows], selected_ids
    )
    return rows, b"".join(lines)


def validate_locked_stage(
    summary_path: Path,
    execution_manifest_path: Path,
    expected_stage: int,
    expected_summary_sha256: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if expected_summary_sha256 is not None:
        require_equal(
            "locked stage summary SHA-256",
            sha256_file(summary_path),
            expected_summary_sha256.lower(),
        )
    execution = read_json(execution_manifest_path)
    require_equal("execution schema", execution.get("schema"), EXECUTION_SCHEMA)
    require_equal("execution stage", execution.get("stage"), expected_stage)
    summary = read_json(summary_path)
    require_equal("locked stage schema", summary.get("schema"), LOCKED_STAGE_SCHEMA)
    require_equal("locked stage claim", summary.get("claim_policy"), CLAIM_POLICY)
    require_equal("locked summary stage", summary.get("stage"), expected_stage)
    require_equal(
        "locked execution manifest hash",
        summary["execution_manifest"]["sha256"],
        sha256_file(execution_manifest_path),
    )
    expected_ids = list(execution["selected_target_ids"])
    actual_ids = [str(row["target_id"]) for row in summary["targets"]]
    require_equal("locked stage target order", actual_ids, expected_ids)
    require_equal("locked stage completed", summary["counts"]["completed"], len(expected_ids))
    for key in TOTAL_KEYS:
        if key not in summary.get("totals", {}):
            raise RuntimeError(f"Locked stage totals missing {key}: {summary_path}")
    return execution, summary


def validate_execution_pair(
    first: dict[str, Any], second: dict[str, Any], label: str
) -> None:
    """Require two complementary executions to use one frozen configuration."""
    checks = (
        ("stage", first["stage"], second["stage"]),
        ("shard_index", first["shard_index"], second["shard_index"]),
        ("num_shards", first["num_shards"], second["num_shards"]),
        ("frozen_config", first["frozen_config"], second["frozen_config"]),
        ("parent_lock", first["parent_lock"]["sha256"], second["parent_lock"]["sha256"]),
        (
            "locked_targets",
            first["parent_lock"]["locked_targets_sha256"],
            second["parent_lock"]["locked_targets_sha256"],
        ),
        ("stock", first["assets"]["stock"]["sha256"], second["assets"]["stock"]["sha256"]),
        (
            "model_manifest",
            first["assets"]["model_manifest"]["fingerprint"],
            second["assets"]["model_manifest"]["fingerprint"],
        ),
    )
    for name, actual, expected in checks:
        require_equal(f"{label} {name}", actual, expected)


def execution_manifest(
    *,
    stage: int,
    lock_path: Path,
    lock: dict[str, Any],
    source: dict[str, Any],
    output_targets: Path,
    targets_payload: bytes,
    selected_ids: list[str],
    shard_index: int,
    num_shards: int,
    code_hashes: dict[str, Any],
    selection: str,
) -> dict[str, Any]:
    return {
        "schema": EXECUTION_SCHEMA,
        "claim_policy": CLAIM_POLICY,
        "baseline_claim_policy": BASELINE_CLAIM,
        "stage": stage,
        "selection": selection,
        "parent_lock": {
            "path": str(lock_path),
            "sha256": sha256_file(lock_path),
            "locked_targets_sha256": lock["assets"]["locked_targets"]["sha256"],
        },
        "source": source,
        "input_targets": {
            "path": str(output_targets),
            "sha256": hashlib.sha256(targets_payload).hexdigest(),
            "records": len(selected_ids),
        },
        "selected_target_ids": selected_ids,
        "shard_index": shard_index,
        "num_shards": num_shards,
        "frozen_config": frozen_stage_config(lock, stage),
        "assets": {
            "stock": lock["assets"]["stock"],
            "model_manifest": lock["assets"]["model_manifest"],
        },
        "verified_code": code_hashes,
        "raw_runner_claim_note": (
            "The frozen Retro*-0 runner retains its historical development-only label. "
            "The execution manifest and finalized locked summary are authoritative."
        ),
    }


def prepare_global(args: argparse.Namespace) -> None:
    if args.expected_stage1_sha256:
        require_equal(
            "Stage-1 summary SHA-256",
            sha256_file(args.stage1_summary),
            args.expected_stage1_sha256.lower(),
        )
    lock, locked_rows, locked_lines, code_hashes = verify_parent_lock(
        args.lock_manifest, args.locked_targets, args.wrapper
    )
    add_protocol_hash(code_hashes)
    failures, source = validate_stage1_summary(
        args.stage1_summary,
        args.lock_manifest,
        lock,
        locked_rows,
        args.expected_parent_records,
    )
    summary = read_json(args.stage1_summary)
    failure_set = set(failures)
    selected_ids = [
        str(row["target_id"])
        for row in summary["targets"]
        if str(row["target_id"]) not in failure_set
    ]
    if args.expected_records is not None:
        require_equal("missing global baseline target count", len(selected_ids), args.expected_records)
    _, payload = select_locked_rows(locked_rows, locked_lines, selected_ids)
    write_frozen(args.output_targets, payload)
    manifest = execution_manifest(
        stage=2,
        lock_path=args.lock_manifest,
        lock=lock,
        source=source,
        output_targets=args.output_targets,
        targets_payload=payload,
        selected_ids=selected_ids,
        shard_index=source["shard_index"],
        num_shards=source["num_shards"],
        code_hashes=code_hashes,
        selection="Stage-1 successes missing from the existing direct Global Retro*-0 result",
    )
    write_frozen(args.output_manifest, canonical_json_bytes(manifest))
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


def combine_stage_summaries(
    source_ids: list[str],
    parts: list[tuple[str, dict[str, Any]]],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    provenance: dict[str, str] = {}
    total_elapsed = 0.0
    total_calls = total_dgta = total_hits = 0
    for label, summary in parts:
        total_elapsed += float(summary["totals"]["elapsed_seconds"])
        total_calls += int(summary["totals"]["syntheseus_model_calls"])
        total_dgta += int(summary["totals"]["dgta_model_calls"])
        total_hits += int(summary["totals"]["dgta_persistent_cache_hits"])
        for row in summary["targets"]:
            target_id = str(row["target_id"])
            if target_id in by_id:
                raise RuntimeError(f"Duplicate result while merging: {target_id}")
            by_id[target_id] = dict(row)
            provenance[target_id] = label
    require_equal("merged target ID set", set(by_id), set(source_ids))
    targets = []
    for target_id in source_ids:
        row = dict(by_id[target_id])
        row["result_source"] = provenance[target_id]
        targets.append(row)
    successful = [row for row in targets if bool(row.get("stock_connected", False))]
    route_lengths = [float(row["reaction_count"]) for row in successful]
    counts = {
        "completed": len(targets),
        "search_success": sum(bool(row.get("success", False)) for row in targets),
        "stock_connected_route": len(successful),
    }
    rates = {
        "search_success": counts["search_success"] / len(targets) if targets else 0.0,
        "stock_connected_route": len(successful) / len(targets) if targets else 0.0,
    }
    means = {
        "elapsed_seconds": total_elapsed / len(targets) if targets else None,
        "route_reactions": mean(route_lengths),
    }
    totals = {
        "elapsed_seconds": total_elapsed,
        "syntheseus_model_calls": total_calls,
        "dgta_model_calls": total_dgta,
        "dgta_persistent_cache_hits": total_hits,
    }
    return targets, counts, rates, {"means": means, "totals": totals}


def merge_global(args: argparse.Namespace) -> None:
    stage1 = read_json(args.stage1_summary)
    source_ids = [str(row["target_id"]) for row in stage1["targets"]]
    existing_execution, existing = validate_locked_stage(
        args.existing_summary,
        args.existing_execution_manifest,
        expected_stage=2,
        expected_summary_sha256=args.expected_existing_sha256,
    )
    missing_execution, missing = validate_locked_stage(
        args.missing_summary,
        args.missing_execution_manifest,
        expected_stage=2,
    )
    validate_execution_pair(existing_execution, missing_execution, "Global executions")
    stage1_failures = {
        str(row["target_id"])
        for row in stage1["targets"]
        if not bool(row.get("stock_connected", row.get("success", False)))
    }
    require_equal(
        "existing Global targets",
        set(existing_execution["selected_target_ids"]),
        stage1_failures,
    )
    require_equal(
        "missing Global targets",
        set(missing_execution["selected_target_ids"]),
        set(source_ids) - stage1_failures,
    )
    targets, counts, rates, aggregate = combine_stage_summaries(
        source_ids,
        [("existing_stage2", existing), ("complementary_global", missing)],
    )
    summary = {
        "schema": "dgta-paroutes-locked-direct-global-summary-v1",
        "claim_policy": BASELINE_CLAIM,
        "configuration": missing_execution["frozen_config"],
        "shard_index": missing_execution["shard_index"],
        "num_shards": missing_execution["num_shards"],
        "sources": {
            "stage1_summary": {
                "path": str(args.stage1_summary),
                "sha256": sha256_file(args.stage1_summary),
            },
            "existing_global": {
                "path": str(args.existing_summary),
                "sha256": sha256_file(args.existing_summary),
            },
            "complementary_global": {
                "path": str(args.missing_summary),
                "sha256": sha256_file(args.missing_summary),
            },
        },
        "counts": counts,
        "rates": rates,
        **aggregate,
        "targets": targets,
    }
    write_frozen(args.output, canonical_json_bytes(summary))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def prepare_conditional(args: argparse.Namespace) -> None:
    lock, locked_rows, locked_lines, code_hashes = verify_parent_lock(
        args.lock_manifest, args.locked_targets, args.wrapper
    )
    add_protocol_hash(code_hashes)
    stage1 = read_json(args.stage1_summary)
    direct_global = read_json(args.direct_global_summary)
    require_equal(
        "direct Global schema",
        direct_global.get("schema"),
        "dgta-paroutes-locked-direct-global-summary-v1",
    )
    require_equal(
        "direct Global Stage-1 source hash",
        direct_global["sources"]["stage1_summary"]["sha256"],
        sha256_file(args.stage1_summary),
    )
    existing_execution, existing = validate_locked_stage(
        args.existing_conditional_summary,
        args.existing_conditional_execution_manifest,
        expected_stage=3,
        expected_summary_sha256=args.expected_existing_conditional_sha256,
    )
    global_failures = [
        str(row["target_id"])
        for row in direct_global["targets"]
        if not bool(row.get("stock_connected", False))
    ]
    existing_ids = set(existing_execution["selected_target_ids"])
    if not existing_ids.issubset(set(global_failures)):
        raise RuntimeError("Existing conditional targets are not a subset of direct Global failures")
    stage1_successes = {
        str(row["target_id"])
        for row in stage1["targets"]
        if bool(row.get("stock_connected", row.get("success", False)))
    }
    selected_ids = [target_id for target_id in global_failures if target_id not in existing_ids]
    if not set(selected_ids).issubset(stage1_successes):
        raise RuntimeError("Complementary conditional targets must come from Stage-1 successes")
    _, payload = select_locked_rows(locked_rows, locked_lines, selected_ids)
    write_frozen(args.output_targets, payload)
    source = {
        "stage": "direct_global",
        "path": str(args.direct_global_summary),
        "sha256": sha256_file(args.direct_global_summary),
        "records": len(direct_global["targets"]),
        "failures": len(global_failures),
        "existing_conditional_records": len(existing_ids),
        "missing_conditional_records": len(selected_ids),
        "shard_index": direct_global["shard_index"],
        "num_shards": direct_global["num_shards"],
    }
    manifest = execution_manifest(
        stage=3,
        lock_path=args.lock_manifest,
        lock=lock,
        source=source,
        output_targets=args.output_targets,
        targets_payload=payload,
        selected_ids=selected_ids,
        shard_index=direct_global["shard_index"],
        num_shards=direct_global["num_shards"],
        code_hashes=code_hashes,
        selection="Direct Global Retro*-0 failures not already evaluated by frozen Stage 3",
    )
    write_frozen(args.output_manifest, canonical_json_bytes(manifest))
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


def merge_final_shard(args: argparse.Namespace) -> None:
    direct_global = read_json(args.direct_global_summary)
    require_equal(
        "direct Global schema",
        direct_global.get("schema"),
        "dgta-paroutes-locked-direct-global-summary-v1",
    )
    existing_execution, existing_conditional = validate_locked_stage(
        args.existing_conditional_summary,
        args.existing_conditional_execution_manifest,
        expected_stage=3,
        expected_summary_sha256=args.expected_existing_conditional_sha256,
    )
    missing_execution, missing_conditional = validate_locked_stage(
        args.missing_conditional_summary,
        args.missing_conditional_execution_manifest,
        expected_stage=3,
    )
    validate_execution_pair(
        existing_execution, missing_execution, "Branch-conditional executions"
    )
    require_equal(
        "conditional/direct shard index",
        missing_execution["shard_index"],
        direct_global["shard_index"],
    )
    global_targets = list(direct_global["targets"])
    global_failures = [
        str(row["target_id"])
        for row in global_targets
        if not bool(row.get("stock_connected", False))
    ]
    conditional_rows: dict[str, dict[str, Any]] = {}
    for summary in (existing_conditional, missing_conditional):
        for row in summary["targets"]:
            target_id = str(row["target_id"])
            if target_id in conditional_rows:
                raise RuntimeError(f"Duplicate conditional result: {target_id}")
            conditional_rows[target_id] = row
    require_equal("conditional coverage of Global failures", set(conditional_rows), set(global_failures))
    final_targets = []
    for global_row in global_targets:
        target_id = str(global_row["target_id"])
        global_success = bool(global_row.get("stock_connected", False))
        conditional_success = (
            bool(conditional_rows[target_id].get("stock_connected", False))
            if not global_success
            else False
        )
        final_targets.append(
            {
                "target_id": target_id,
                "global_success": global_success,
                "conditional_success": conditional_success,
                "success": global_success or conditional_success,
                "success_stage": (
                    "global" if global_success else "branch_conditional" if conditional_success else None
                ),
            }
        )
    successes = sum(row["success"] for row in final_targets)
    conditional_totals = {
        key: existing_conditional["totals"][key] + missing_conditional["totals"][key]
        for key in TOTAL_KEYS
    }
    totals = {
        key: direct_global["totals"][key] + conditional_totals[key]
        for key in conditional_totals
    }
    summary = {
        "schema": "dgta-paroutes-locked-direct-retrostar-cascade-shard-v1",
        "claim_policy": BASELINE_CLAIM,
        "shard_index": direct_global["shard_index"],
        "num_shards": direct_global["num_shards"],
        "counts": {
            "completed": len(final_targets),
            "global_success": direct_global["counts"]["stock_connected_route"],
            "conditional_input": len(global_failures),
            "conditional_success": sum(row["conditional_success"] for row in final_targets),
            "final_success": successes,
        },
        "rates": {"final_success": successes / len(final_targets)},
        "wilson_95": wilson(successes, len(final_targets)),
        "totals": totals,
        "sources": {
            "direct_global": {
                "path": str(args.direct_global_summary),
                "sha256": sha256_file(args.direct_global_summary),
            },
            "existing_conditional": {
                "path": str(args.existing_conditional_summary),
                "sha256": sha256_file(args.existing_conditional_summary),
            },
            "complementary_conditional": {
                "path": str(args.missing_conditional_summary),
                "sha256": sha256_file(args.missing_conditional_summary),
            },
        },
        "targets": final_targets,
    }
    write_frozen(args.output, canonical_json_bytes(summary))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def cascade_status(
    stage1: dict[str, Any], stage2: dict[str, Any], stage3: dict[str, Any]
) -> dict[str, bool]:
    status = {
        str(row["target_id"]): bool(row.get("stock_connected", row.get("success", False)))
        for row in stage1["targets"]
    }
    for summary in (stage2, stage3):
        for row in summary["targets"]:
            target_id = str(row["target_id"])
            status[target_id] = status.get(target_id, False) or bool(
                row.get("stock_connected", False)
            )
    return status


def validate_weighted_cascade(
    stage1: dict[str, Any], stage2: dict[str, Any], stage3: dict[str, Any], shard: int
) -> None:
    require_equal(
        f"Stage-1 shard {shard} schema",
        stage1.get("schema"),
        "dgta-weighted-astar-pilot-summary-v1",
    )
    require_equal(
        f"Stage-1 shard {shard} index", int(stage1["run_config"]["shard_index"]), shard
    )
    require_equal(f"Stage-2 shard {shard} schema", stage2.get("schema"), LOCKED_STAGE_SCHEMA)
    require_equal(f"Stage-2 shard {shard} stage", stage2.get("stage"), 2)
    require_equal(f"Stage-3 shard {shard} schema", stage3.get("schema"), LOCKED_STAGE_SCHEMA)
    require_equal(f"Stage-3 shard {shard} stage", stage3.get("stage"), 3)
    stage1_failures = [
        str(row["target_id"])
        for row in stage1["targets"]
        if not bool(row.get("stock_connected", row.get("success", False)))
    ]
    stage2_ids = [str(row["target_id"]) for row in stage2["targets"]]
    require_equal(f"Stage-2 shard {shard} coverage", stage2_ids, stage1_failures)
    stage2_failures = [
        str(row["target_id"])
        for row in stage2["targets"]
        if not bool(row.get("stock_connected", False))
    ]
    stage3_ids = [str(row["target_id"]) for row in stage3["targets"]]
    require_equal(f"Stage-3 shard {shard} coverage", stage3_ids, stage2_failures)


def order_direct_shards(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    require_equal("direct shard count", len(summaries), 2)
    by_index: dict[int, dict[str, Any]] = {}
    for summary in summaries:
        shard = int(summary["shard_index"])
        if shard in by_index:
            raise RuntimeError(f"Duplicate direct shard index: {shard}")
        require_equal(f"direct shard {shard} num_shards", int(summary["num_shards"]), 2)
        by_index[shard] = summary
    require_equal("direct shard indices", set(by_index), {0, 1})
    return [by_index[0], by_index[1]]


def combine_final(args: argparse.Namespace) -> None:
    direct_shards = order_direct_shards(
        [read_json(path) for path in args.direct_shard_summary]
    )
    for index, summary in enumerate(direct_shards):
        require_equal(
            f"direct shard {index} schema",
            summary.get("schema"),
            "dgta-paroutes-locked-direct-retrostar-cascade-shard-v1",
        )
    direct_rows = [row for summary in direct_shards for row in summary["targets"]]
    require_equal("direct target rows", len(direct_rows), 500)
    direct = {str(row["target_id"]): bool(row["success"]) for row in direct_rows}
    if len(direct) != 500:
        raise RuntimeError(f"Expected 500 unique direct-baseline targets, found {len(direct)}")

    stage1 = [read_json(path) for path in args.stage1_summary]
    stage2 = [read_json(path) for path in args.stage2_summary]
    stage3 = [read_json(path) for path in args.stage3_summary]
    require_equal("Stage-1 summary count", len(stage1), 2)
    require_equal("Stage-2 summary count", len(stage2), 2)
    require_equal("Stage-3 summary count", len(stage3), 2)
    stage1_by_index = {int(item["run_config"]["shard_index"]): item for item in stage1}
    require_equal("Stage-1 shard indices", set(stage1_by_index), {0, 1})
    stage1 = [stage1_by_index[0], stage1_by_index[1]]
    # Stage-2/3 locked summaries do not store shard_index directly. Their exact
    # ordered target coverage below binds each CLI argument to the matching shard.
    for index in range(2):
        validate_weighted_cascade(stage1[index], stage2[index], stage3[index], index)
    weighted: dict[str, bool] = {}
    for index in range(2):
        shard_status = cascade_status(stage1[index], stage2[index], stage3[index])
        overlap = set(weighted) & set(shard_status)
        if overlap:
            raise RuntimeError(f"Duplicate Weighted-A* cascade IDs: {sorted(overlap)[:3]}")
        weighted.update(shard_status)
    require_equal("paired target IDs", set(direct), set(weighted))
    both = only_weighted = only_direct = neither = 0
    targets = []
    for target_id in sorted(direct):
        w = weighted[target_id]
        d = direct[target_id]
        both += int(w and d)
        only_weighted += int(w and not d)
        only_direct += int(d and not w)
        neither += int(not w and not d)
        targets.append({"target_id": target_id, "weighted_first": w, "direct_retrostar": d})
    weighted_success = both + only_weighted
    direct_success = both + only_direct
    direct_totals = {
        key: sum(summary["totals"][key] for summary in direct_shards)
        for key in TOTAL_KEYS
    }
    direct_totals["search_requests_or_calls"] = direct_totals[
        "syntheseus_model_calls"
    ]
    weighted_totals = {
        "elapsed_seconds": sum(
            float(item["totals"]["elapsed_seconds"])
            for group in (stage1, stage2, stage3)
            for item in group
        ),
        "search_requests_or_calls": (
            sum(int(item["totals"]["expansion_requests"]) for item in stage1)
            + sum(
                int(item["totals"]["syntheseus_model_calls"])
                for group in (stage2, stage3)
                for item in group
            )
        ),
    }
    output = {
        "schema": "dgta-paroutes-locked-search-strategy-comparison-v1",
        "claim_policy": BASELINE_CLAIM,
        "records": 500,
        "counts": {
            "both_success": both,
            "weighted_first_only": only_weighted,
            "direct_retrostar_only": only_direct,
            "neither_success": neither,
            "weighted_first_success": weighted_success,
            "direct_retrostar_success": direct_success,
        },
        "rates": {
            "weighted_first_success": weighted_success / 500,
            "direct_retrostar_success": direct_success / 500,
            "absolute_difference_direct_minus_weighted": (
                direct_success - weighted_success
            ) / 500,
        },
        "wilson_95": {
            "weighted_first": wilson(weighted_success, 500),
            "direct_retrostar": wilson(direct_success, 500),
        },
        "paired_exact_mcnemar_p": exact_mcnemar(only_weighted, only_direct),
        "comparison_scope": {
            "success_rate": "valid paired comparison on the same frozen 500 targets",
            "search_requests_or_calls": (
                "valid algorithmic-work comparison: Weighted-A* expansion requests versus "
                "Syntheseus reaction-model calls"
            ),
            "elapsed_seconds": (
                "descriptive only, not a fair cold-start timing comparison; reconstructed "
                "Direct Retro*-0 outcomes reuse runs and persistent caches from the completed "
                "Weighted-A* fallback cascade"
            ),
            "dgta_model_calls_and_cache_hits": (
                "descriptive only because persistent cache state differs between components"
            ),
        },
        "totals": {
            "weighted_first": weighted_totals,
            "direct_retrostar": direct_totals,
        },
        "source_hashes": {
            "direct_shards": [sha256_file(path) for path in args.direct_shard_summary],
            "stage1": [sha256_file(path) for path in args.stage1_summary],
            "stage2": [sha256_file(path) for path in args.stage2_summary],
            "stage3": [sha256_file(path) for path in args.stage3_summary],
        },
        "targets": targets,
    }
    write_frozen(args.output, canonical_json_bytes(output))
    print(json.dumps(output, indent=2, ensure_ascii=False))


def add_common_prepare(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--lock-manifest", type=Path, required=True)
    parser.add_argument("--locked-targets", type=Path, required=True)
    parser.add_argument("--wrapper", type=Path)
    parser.add_argument("--output-targets", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)

    global_parser = commands.add_parser("prepare-global")
    add_common_prepare(global_parser)
    global_parser.add_argument("--stage1-summary", type=Path, required=True)
    global_parser.add_argument("--expected-stage1-sha256")
    global_parser.add_argument("--expected-parent-records", type=int, default=250)
    global_parser.add_argument("--expected-records", type=int)

    merge_global_parser = commands.add_parser("merge-global")
    merge_global_parser.add_argument("--stage1-summary", type=Path, required=True)
    merge_global_parser.add_argument("--existing-execution-manifest", type=Path, required=True)
    merge_global_parser.add_argument("--existing-summary", type=Path, required=True)
    merge_global_parser.add_argument("--expected-existing-sha256")
    merge_global_parser.add_argument("--missing-execution-manifest", type=Path, required=True)
    merge_global_parser.add_argument("--missing-summary", type=Path, required=True)
    merge_global_parser.add_argument("--output", type=Path, required=True)

    conditional_parser = commands.add_parser("prepare-conditional")
    add_common_prepare(conditional_parser)
    conditional_parser.add_argument("--stage1-summary", type=Path, required=True)
    conditional_parser.add_argument("--direct-global-summary", type=Path, required=True)
    conditional_parser.add_argument(
        "--existing-conditional-execution-manifest", type=Path, required=True
    )
    conditional_parser.add_argument("--existing-conditional-summary", type=Path, required=True)
    conditional_parser.add_argument("--expected-existing-conditional-sha256")

    merge_final_parser = commands.add_parser("merge-final-shard")
    merge_final_parser.add_argument("--direct-global-summary", type=Path, required=True)
    merge_final_parser.add_argument(
        "--existing-conditional-execution-manifest", type=Path, required=True
    )
    merge_final_parser.add_argument("--existing-conditional-summary", type=Path, required=True)
    merge_final_parser.add_argument("--expected-existing-conditional-sha256")
    merge_final_parser.add_argument(
        "--missing-conditional-execution-manifest", type=Path, required=True
    )
    merge_final_parser.add_argument("--missing-conditional-summary", type=Path, required=True)
    merge_final_parser.add_argument("--output", type=Path, required=True)

    combine_parser = commands.add_parser("combine-final")
    combine_parser.add_argument("--direct-shard-summary", type=Path, action="append", required=True)
    combine_parser.add_argument("--stage1-summary", type=Path, action="append", required=True)
    combine_parser.add_argument("--stage2-summary", type=Path, action="append", required=True)
    combine_parser.add_argument("--stage3-summary", type=Path, action="append", required=True)
    combine_parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    functions = {
        "prepare-global": prepare_global,
        "merge-global": merge_global,
        "prepare-conditional": prepare_conditional,
        "merge-final-shard": merge_final_shard,
        "combine-final": combine_final,
    }
    functions[args.command](args)


if __name__ == "__main__":
    main()

