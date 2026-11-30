#!/usr/bin/env python3
"""Freeze, execute, and combine the Phase-33 full-n5 fallback cascade."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import locked1000_reranker_ablation_protocol as common


FULL_FREEZE_SCHEMA = "dgta-paroutes-n5-full-final-freeze-v1"
STAGE1_SCHEMA = "dgta-paroutes-n5-full-final-stage1-summary-v1"
MANIFEST_SCHEMA = "dgta-paroutes-n5-full-final-fallback-freeze-v1"
EXECUTION_SCHEMA = "dgta-paroutes-n5-full-final-fallback-execution-v1"
LOCKED_SCHEMA = "dgta-paroutes-n5-full-final-fallback-shard-v1"
COMBINED_SCHEMA = "dgta-paroutes-n5-full-final-cascade-summary-v1"
RAW_SCHEMA = "dgta-syntheseus-retrostar-pilot-summary-v1"
CLAIM_POLICY = "STANDARD_PAROUTES_N5_FINAL_FALLBACK_EVALUATION"
CACHE_POLICY = "confirmatory_per_shard_persistent_cache"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def frozen_json(path: Path, value: dict[str, Any]) -> None:
    payload = (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )
    if path.exists():
        if path.read_bytes() != payload:
            raise RuntimeError(f"Frozen output differs from existing file: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def frozen_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    payload = b"".join(
        (json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
        for row in rows
    )
    if path.exists():
        if path.read_bytes() != payload:
            raise RuntimeError(f"Frozen output differs from existing file: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def wilson(successes: int, records: int) -> dict[str, float]:
    if records == 0:
        return {"low": 0.0, "high": 0.0}
    z = 1.959963984540054
    rate = successes / records
    denominator = 1.0 + z * z / records
    center = (rate + z * z / (2.0 * records)) / denominator
    margin = z * math.sqrt(
        rate * (1.0 - rate) / records + z * z / (4.0 * records * records)
    ) / denominator
    return {"low": center - margin, "high": center + margin}


def generation_config(probability_mode: str) -> dict[str, Any]:
    return {
        "atom_threshold": 0.85,
        "candidates_per_branch": 5,
        "num_beams": 5,
        "max_input_length": 1024,
        "max_new_tokens": 256,
        "decoding": "deterministic_beam_search",
        "branch_mode": "dual",
        "probability_mode": probability_mode,
        "ranking_mode": "learned_reranker",
        "branch_prior": (
            {"global": 1.0}
            if probability_mode == "global_softmax"
            else {"edit": 1.0, "product": 1.0}
        ),
        "probability_interpretation": (
            "globally_normalized_probability"
            if probability_mode == "global_softmax"
            else "best_within_branch_search_score_not_global_probability"
        ),
    }


def fallback_config(stage: int, model_fingerprint: str) -> dict[str, Any]:
    probability_mode = "global_softmax" if stage == 2 else "branch_conditional_max"
    generation = generation_config(probability_mode)
    return {
        "stage": stage,
        "algorithm": "Syntheseus Retro*-0",
        "value_function": "constant_zero",
        "reaction_cost": "negative_log_policy_probability",
        "stop_condition": "first_stock_connected_solution_or_limit",
        "model_call_limit": 100,
        "time_limit_seconds": 300.0,
        "branch_mode": "dual",
        "probability_mode": probability_mode,
        "ranking_mode": "learned_reranker",
        "seed": 42,
        "generation": generation,
        "expected_cache_namespace": common.stable_hash(
            {"manifest_fingerprint": model_fingerprint, "generation": generation}
        ),
    }


def code_relpaths() -> list[str]:
    return [
        "experiments/weighted_astar_v1/ranking_policies.py",
        "experiments/weighted_astar_v1/single_step_expander.py",
        "experiments/weighted_astar_v1/syntheseus_adapter.py",
        "experiments/weighted_astar_v1/run_syntheseus_retrostar_smoke.py",
        "experiments/weighted_astar_v1/run_syntheseus_retrostar_pilot.py",
        "experiments/weighted_astar_v1/locked1000_reranker_ablation_protocol.py",
        "experiments/weighted_astar_v1/full_n5_fallback_protocol.py",
        "experiments/weighted_astar_v1/run_freeze_full_n5_fallback.sh",
        "experiments/weighted_astar_v1/run_full_n5_fallback_shard.sh",
        "experiments/weighted_astar_v1/run_full_n5_fallback_gpu.sh",
        "experiments/weighted_astar_v1/combine_full_n5_fallback.sh",
    ]


def ordered_stage1_rows(
    targets: list[dict[str, Any]], stage1_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    target_ids = [str(row["target_id"]) for row in targets]
    result_ids = [str(row["target_id"]) for row in stage1_rows]
    common.require_equal("Stage-1 per-target order", result_ids, target_ids)
    common.require_equal("unique Stage-1 IDs", len(set(result_ids)), len(result_ids))
    return stage1_rows


def command_freeze(args: argparse.Namespace) -> None:
    sources = {
        "full freeze manifest": (args.full_freeze_manifest, args.expected_full_freeze_sha256),
        "Stage-1 summary": (args.stage1_summary, args.expected_stage1_summary_sha256),
        "Stage-1 per-target": (args.stage1_per_target, args.expected_stage1_per_target_sha256),
    }
    for label, (path, expected) in sources.items():
        common.require_equal(label + " SHA-256", sha256_file(path), expected.lower())

    full_freeze = common.load_json(args.full_freeze_manifest)
    common.require_equal("full freeze schema", full_freeze.get("schema"), FULL_FREEZE_SCHEMA)
    stage1 = common.load_json(args.stage1_summary)
    common.require_equal("Stage-1 schema", stage1.get("schema"), STAGE1_SCHEMA)
    common.require_equal("Stage-1 records", stage1["results"]["records"], args.expected_records)
    common.require_equal(
        "Stage-1 successes",
        stage1["results"]["stock_connected_routes"],
        args.expected_stage1_successes,
    )

    targets_path = Path(full_freeze["assets"]["jsonl_targets"]["path"])
    stock_path = Path(full_freeze["assets"]["stock"]["path"])
    model_manifest_path = Path(full_freeze["assets"]["model_manifest"]["path"])
    common.require_equal(
        "targets SHA-256",
        sha256_file(targets_path),
        full_freeze["assets"]["jsonl_targets"]["sha256"],
    )
    common.require_equal(
        "stock SHA-256", sha256_file(stock_path), full_freeze["assets"]["stock"]["sha256"]
    )
    common.require_equal(
        "model manifest SHA-256",
        sha256_file(model_manifest_path),
        full_freeze["assets"]["model_manifest"]["sha256"],
    )
    common.require_equal(
        "Stage-1 targets SHA-256",
        stage1["sources"]["targets"]["sha256"],
        full_freeze["assets"]["jsonl_targets"]["sha256"],
    )
    common.require_equal("Stage-1 configuration", stage1["configuration"], full_freeze["configuration"])

    targets = common.read_jsonl(targets_path)
    stage1_rows = ordered_stage1_rows(targets, common.read_jsonl(args.stage1_per_target))
    common.require_equal("target records", len(targets), args.expected_records)
    successes = sum(bool(row["success"]) for row in stage1_rows)
    total_requests = sum(int(row["logical_requests"]) for row in stage1_rows)
    common.require_equal("per-target success count", successes, args.expected_stage1_successes)
    common.require_equal(
        "per-target request total", total_requests, stage1["results"]["logical_requests"]["total"]
    )

    failure_ids = {
        str(row["target_id"]) for row in stage1_rows if not bool(row["success"])
    }
    common.require_equal("Stage-1 failures", len(failure_ids), args.expected_failures)
    failure_rows = [row for row in targets if str(row["target_id"]) in failure_ids]
    common.require_equal("failure target records", len(failure_rows), args.expected_failures)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    failure_path = args.output_dir / "stage1_failure_targets.jsonl"
    frozen_jsonl(failure_path, failure_rows)

    model_manifest = common.load_json(model_manifest_path)
    if not isinstance(model_manifest.get("fingerprint"), str):
        raise RuntimeError("Model manifest has no fingerprint")
    code: dict[str, Any] = {}
    for relative in code_relpaths():
        path = args.repo_root.resolve() / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        code[relative] = {"path": str(path), "sha256": sha256_file(path)}

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "claim_policy": CLAIM_POLICY,
        "purpose": (
            "Run the predeclared two-stage Retro*-0 fallback only on the 1,600 frozen "
            "failures of the final full-n5 Weighted A* Stage 1."
        ),
        "sources": {
            "full_freeze_manifest": {
                "path": str(args.full_freeze_manifest),
                "sha256": sha256_file(args.full_freeze_manifest),
            },
            "stage1_summary": {
                "path": str(args.stage1_summary),
                "sha256": sha256_file(args.stage1_summary),
            },
            "stage1_per_target": {
                "path": str(args.stage1_per_target),
                "sha256": sha256_file(args.stage1_per_target),
            },
            "targets": {
                "path": str(targets_path),
                "sha256": sha256_file(targets_path),
                "records": len(targets),
            },
        },
        "selection": {
            "policy": "source-order failures from the frozen full-n5 Stage-1 per-target output",
            "stage1_successes": successes,
            "stage1_failures": len(failure_rows),
            "fallback_tuning_after_selection": False,
        },
        "failure_targets": {
            "path": str(failure_path),
            "sha256": sha256_file(failure_path),
            "records": len(failure_rows),
        },
        "assets": {
            "stock": full_freeze["assets"]["stock"],
            "model_manifest": {
                **full_freeze["assets"]["model_manifest"],
                "fingerprint": model_manifest["fingerprint"],
            },
        },
        "frozen_fallback": {
            "stage_2": fallback_config(2, model_manifest["fingerprint"]),
            "stage_3": fallback_config(3, model_manifest["fingerprint"]),
            "num_shards": args.num_shards,
            "cache_policy": CACHE_POLICY,
            "execution": "Stage 3 runs only for failures of Stage 2 in the same deterministic shard.",
        },
        "software": {"code": code},
        "analysis": {
            "primary": "final stock-connected success on all 10,000 targets",
            "report": [
                "stage contribution",
                "Wilson 95% confidence interval",
                "logical requests by stage",
                "successes per 1,000 logical requests",
                "descriptive GPU search seconds",
            ],
            "boundary": (
                "The cascade has up to three stage budgets and is not a same-budget ranking "
                "against single-stage search baselines."
            ),
        },
    }
    output = args.output_dir / "freeze_manifest.json"
    frozen_json(output, manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


def load_manifest(path: Path, repo_root: Path) -> dict[str, Any]:
    manifest = common.load_json(path)
    common.require_equal("fallback manifest schema", manifest.get("schema"), MANIFEST_SCHEMA)
    common.validate_software(manifest, repo_root.resolve())
    for key in ("failure_targets",):
        record = manifest[key]
        common.require_equal(key + " SHA-256", sha256_file(Path(record["path"])), record["sha256"])
    for key in ("stock", "model_manifest"):
        record = manifest["assets"][key]
        common.require_equal(key + " SHA-256", sha256_file(Path(record["path"])), record["sha256"])
    for key in ("full_freeze_manifest", "stage1_summary", "stage1_per_target", "targets"):
        record = manifest["sources"][key]
        common.require_equal(key + " SHA-256", sha256_file(Path(record["path"])), record["sha256"])
    return manifest


def command_prepare(args: argparse.Namespace) -> None:
    manifest = load_manifest(args.manifest, args.repo_root)
    common.require_equal("number of shards", args.num_shards, manifest["frozen_fallback"]["num_shards"])
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid shard index")
    failure_rows = common.read_jsonl(Path(manifest["failure_targets"]["path"]))
    if args.stage == 2:
        selected = [
            row
            for position, row in enumerate(failure_rows)
            if position % args.num_shards == args.shard_index
        ]
        source = manifest["sources"]["stage1_per_target"]
    else:
        if args.source_summary is None or args.source_execution_manifest is None:
            raise ValueError("Stage 3 requires --source-summary and --source-execution-manifest")
        source_execution = common.load_json(args.source_execution_manifest)
        common.require_equal("source execution schema", source_execution.get("schema"), EXECUTION_SCHEMA)
        common.require_equal("source execution stage", source_execution.get("stage"), 2)
        common.require_equal("source shard", source_execution.get("shard_index"), args.shard_index)
        common.require_equal("source shards", source_execution.get("num_shards"), args.num_shards)
        common.require_equal(
            "source manifest hash", source_execution["manifest"]["sha256"], sha256_file(args.manifest)
        )
        source_summary = common.load_json(args.source_summary)
        common.require_equal("source summary schema", source_summary.get("schema"), LOCKED_SCHEMA)
        common.require_equal("source summary stage", source_summary.get("stage"), 2)
        common.require_equal(
            "source execution hash",
            source_summary["execution_manifest"]["sha256"],
            sha256_file(args.source_execution_manifest),
        )
        common.require_equal(
            "source completed", source_summary["counts"]["completed"], len(source_execution["selected_target_ids"])
        )
        source_ids = [str(row["target_id"]) for row in source_summary["targets"]]
        common.require_equal("source target order", source_ids, source_execution["selected_target_ids"])
        failures = {
            str(row["target_id"])
            for row in source_summary["targets"]
            if not bool(row.get("stock_connected", False))
        }
        by_id = {str(row["target_id"]): row for row in failure_rows}
        selected = [
            by_id[target_id]
            for target_id in source_execution["selected_target_ids"]
            if target_id in failures
        ]
        source = {
            "summary": {"path": str(args.source_summary), "sha256": sha256_file(args.source_summary)},
            "execution_manifest": {
                "path": str(args.source_execution_manifest),
                "sha256": sha256_file(args.source_execution_manifest),
            },
        }
    frozen_jsonl(args.output_targets, selected)
    execution = {
        "schema": EXECUTION_SCHEMA,
        "claim_policy": CLAIM_POLICY,
        "stage": args.stage,
        "manifest": {"path": str(args.manifest), "sha256": sha256_file(args.manifest)},
        "source": source,
        "input_targets": {
            "path": str(args.output_targets),
            "sha256": sha256_file(args.output_targets),
            "records": len(selected),
        },
        "selected_target_ids": [str(row["target_id"]) for row in selected],
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "frozen_config": manifest["frozen_fallback"][f"stage_{args.stage}"],
    }
    frozen_json(args.output_manifest, execution)
    print(json.dumps(execution, indent=2, ensure_ascii=False), flush=True)


def validate_raw(execution: dict[str, Any], raw: dict[str, Any], manifest: dict[str, Any]) -> None:
    common.require_equal("raw summary schema", raw.get("schema"), RAW_SCHEMA)
    common.require_equal("raw claim policy", raw.get("claim_policy"), CLAIM_POLICY)
    config = raw["run_config"]
    frozen = execution["frozen_config"]
    expected = {
        "algorithm": frozen["algorithm"],
        "value_function": frozen["value_function"],
        "reaction_cost": frozen["reaction_cost"],
        "stop_condition": frozen["stop_condition"],
        "model_call_limit": frozen["model_call_limit"],
        "time_limit_seconds": frozen["time_limit_seconds"],
        "branch_mode": frozen["branch_mode"],
        "probability_mode": frozen["probability_mode"],
        "ranking_mode": frozen["ranking_mode"],
        "seed": frozen["seed"],
        "targets_sha256": execution["input_targets"]["sha256"],
        "stock_sha256": manifest["assets"]["stock"]["sha256"],
        "manifest_fingerprint": manifest["assets"]["model_manifest"]["fingerprint"],
        "cache_namespace": frozen["expected_cache_namespace"],
        "cache_policy": CACHE_POLICY,
        "claim_policy": CLAIM_POLICY,
        "runner_sha256": manifest["software"]["code"][
            "experiments/weighted_astar_v1/run_syntheseus_retrostar_pilot.py"
        ]["sha256"],
    }
    mismatches = {
        key: {"actual": config.get(key), "expected": value}
        for key, value in expected.items()
        if config.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"Raw fallback configuration mismatch: {mismatches}")
    common.require_equal("raw selected IDs", config["selected_target_ids"], execution["selected_target_ids"])
    common.require_equal("raw completed", raw["counts"]["completed"], len(execution["selected_target_ids"]))
    common.require_equal("raw over-limit count", raw["counts"]["targets_over_request_limit"], 0)


def command_finalize(args: argparse.Namespace) -> None:
    manifest = load_manifest(args.manifest, args.repo_root)
    execution = common.load_json(args.execution_manifest)
    common.require_equal("execution schema", execution.get("schema"), EXECUTION_SCHEMA)
    common.require_equal("execution manifest hash", execution["manifest"]["sha256"], sha256_file(args.manifest))
    if execution["input_targets"]["records"] == 0:
        result = {
            "schema": LOCKED_SCHEMA,
            "claim_policy": CLAIM_POLICY,
            "stage": execution["stage"],
            "execution_manifest": {
                "path": str(args.execution_manifest),
                "sha256": sha256_file(args.execution_manifest),
            },
            "raw_summary": None,
            "counts": {"completed": 0, "search_success": 0, "stock_connected_route": 0},
            "totals": {"elapsed_seconds": 0.0, "syntheseus_model_calls": 0},
            "targets": [],
        }
        frozen_json(args.output, result)
        print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
        return
    if args.raw_summary is None:
        raise ValueError("Non-empty execution requires --raw-summary")
    raw = common.load_json(args.raw_summary)
    validate_raw(execution, raw, manifest)
    enriched = []
    for row in raw["targets"]:
        target_id = str(row["target_id"])
        detail_path = args.raw_summary.parent / "targets" / f"{target_id}.json"
        detail = common.load_json(detail_path)
        common.require_equal("raw target schema", detail.get("schema"), "dgta-syntheseus-retrostar-pilot-target-v1")
        common.require_equal("raw target ID", str(detail["target"]["target_id"]), target_id)
        common.require_equal("raw target fingerprint", detail["run_fingerprint"], raw["run_config"]["run_fingerprint"])
        requests = int(detail["result"].get("syntheseus_model_calls") or 0)
        if requests > execution["frozen_config"]["model_call_limit"]:
            raise RuntimeError(f"Request limit exceeded for {target_id}: {requests}")
        enriched.append(
            {
                **row,
                "requests": requests,
                "detail": {"path": str(detail_path), "sha256": sha256_file(detail_path)},
            }
        )
    common.require_equal(
        "locked target order",
        [str(row["target_id"]) for row in enriched],
        execution["selected_target_ids"],
    )
    result = {
        "schema": LOCKED_SCHEMA,
        "claim_policy": CLAIM_POLICY,
        "stage": execution["stage"],
        "execution_manifest": {
            "path": str(args.execution_manifest),
            "sha256": sha256_file(args.execution_manifest),
        },
        "raw_summary": {"path": str(args.raw_summary), "sha256": sha256_file(args.raw_summary)},
        "run_config": raw["run_config"],
        "counts": raw["counts"],
        "rates": raw["rates"],
        "means": raw["means"],
        "totals": raw["totals"],
        "targets": enriched,
    }
    frozen_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


def merge_locked(
    paths: list[Path], stage: int, manifest_path: Path, expected_shards: int
) -> dict[str, dict[str, Any]]:
    manifest_sha = sha256_file(manifest_path)
    merged: dict[str, dict[str, Any]] = {}
    seen_shards: set[int] = set()
    for path in paths:
        summary = common.load_json(path)
        common.require_equal("locked schema", summary.get("schema"), LOCKED_SCHEMA)
        common.require_equal("locked stage", summary.get("stage"), stage)
        execution_path = Path(summary["execution_manifest"]["path"])
        common.require_equal(
            "execution SHA-256", sha256_file(execution_path), summary["execution_manifest"]["sha256"]
        )
        execution = common.load_json(execution_path)
        common.require_equal("execution schema", execution.get("schema"), EXECUTION_SCHEMA)
        common.require_equal("execution stage", execution.get("stage"), stage)
        common.require_equal("execution manifest", execution["manifest"]["sha256"], manifest_sha)
        common.require_equal("execution shards", execution["num_shards"], expected_shards)
        shard = int(execution["shard_index"])
        if shard in seen_shards:
            raise RuntimeError(f"Duplicate shard {shard} for Stage {stage}")
        seen_shards.add(shard)
        common.require_equal("completed targets", summary["counts"]["completed"], len(execution["selected_target_ids"]))
        common.require_equal(
            "summary target order",
            [str(row["target_id"]) for row in summary["targets"]],
            execution["selected_target_ids"],
        )
        for row in summary["targets"]:
            target_id = str(row["target_id"])
            if target_id in merged:
                raise RuntimeError(f"Duplicate fallback target: {target_id}")
            if int(row["requests"]) > 100:
                raise RuntimeError(f"Request limit exceeded for {target_id}")
            merged[target_id] = row
    common.require_equal("shard coverage", seen_shards, set(range(expected_shards)))
    return merged


def reconstruct_target(
    source: dict[str, Any],
    stage2: dict[str, dict[str, Any]],
    stage3: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    target_id = str(source["target_id"])
    requests1 = int(source["logical_requests"])
    elapsed1 = float(source["elapsed_seconds"])
    if bool(source["success"]):
        return {
            "target_id": target_id,
            "success": True,
            "selected_stage": 1,
            "reaction_count": source.get("reaction_count"),
            "stage_requests": {"stage_1": requests1, "stage_2": 0, "stage_3": 0},
            "stage_elapsed_seconds": {"stage_1": elapsed1, "stage_2": 0.0, "stage_3": 0.0},
        }
    if target_id not in stage2:
        raise RuntimeError(f"Missing Stage-2 result for {target_id}")
    second = stage2[target_id]
    requests2 = int(second["requests"])
    elapsed2 = float(second["elapsed_seconds"])
    if bool(second.get("stock_connected", False)):
        return {
            "target_id": target_id,
            "success": True,
            "selected_stage": 2,
            "reaction_count": second.get("reaction_count"),
            "stage_requests": {"stage_1": requests1, "stage_2": requests2, "stage_3": 0},
            "stage_elapsed_seconds": {"stage_1": elapsed1, "stage_2": elapsed2, "stage_3": 0.0},
        }
    if target_id not in stage3:
        raise RuntimeError(f"Missing Stage-3 result for {target_id}")
    third = stage3[target_id]
    requests3 = int(third["requests"])
    elapsed3 = float(third["elapsed_seconds"])
    success = bool(third.get("stock_connected", False))
    return {
        "target_id": target_id,
        "success": success,
        "selected_stage": 3 if success else None,
        "reaction_count": third.get("reaction_count") if success else None,
        "stage_requests": {"stage_1": requests1, "stage_2": requests2, "stage_3": requests3},
        "stage_elapsed_seconds": {"stage_1": elapsed1, "stage_2": elapsed2, "stage_3": elapsed3},
    }


def command_combine(args: argparse.Namespace) -> None:
    manifest = load_manifest(args.manifest, args.repo_root)
    num_shards = int(manifest["frozen_fallback"]["num_shards"])
    common.require_equal("Stage-2 summary count", len(args.stage2_summary), num_shards)
    common.require_equal("Stage-3 summary count", len(args.stage3_summary), num_shards)
    targets = common.read_jsonl(Path(manifest["sources"]["targets"]["path"]))
    stage1_rows = ordered_stage1_rows(
        targets, common.read_jsonl(Path(manifest["sources"]["stage1_per_target"]["path"]))
    )
    stage2 = merge_locked(args.stage2_summary, 2, args.manifest, num_shards)
    stage3 = merge_locked(args.stage3_summary, 3, args.manifest, num_shards)
    failure_ids = {str(row["target_id"]) for row in stage1_rows if not bool(row["success"])}
    common.require_equal("Stage-2 failure coverage", set(stage2), failure_ids)
    stage2_failures = {
        target_id for target_id, row in stage2.items() if not bool(row.get("stock_connected", False))
    }
    common.require_equal("Stage-3 conditional coverage", set(stage3), stage2_failures)

    rows = [reconstruct_target(row, stage2, stage3) for row in stage1_rows]
    successes = [row for row in rows if row["success"]]
    contributions = Counter(row["selected_stage"] for row in successes)
    stage_requests = {
        f"stage_{stage}": sum(int(row["stage_requests"][f"stage_{stage}"]) for row in rows)
        for stage in (1, 2, 3)
    }
    stage_elapsed = {
        f"stage_{stage}": sum(float(row["stage_elapsed_seconds"][f"stage_{stage}"]) for row in rows)
        for stage in (1, 2, 3)
    }
    total_requests = sum(stage_requests.values())
    reaction_counts = [float(row["reaction_count"]) for row in successes if row["reaction_count"] is not None]
    common.require_equal("successful reaction counts", len(reaction_counts), len(successes))
    summary = {
        "schema": COMBINED_SCHEMA,
        "claim_policy": CLAIM_POLICY,
        "manifest": {"path": str(args.manifest), "sha256": sha256_file(args.manifest)},
        "sources": {
            "stage1_summary": manifest["sources"]["stage1_summary"],
            "stage1_per_target": manifest["sources"]["stage1_per_target"],
            "stage2": [
                {"path": str(path), "sha256": sha256_file(path)} for path in args.stage2_summary
            ],
            "stage3": [
                {"path": str(path), "sha256": sha256_file(path)} for path in args.stage3_summary
            ],
        },
        "configuration": manifest["frozen_fallback"],
        "results": {
            "records": len(rows),
            "stock_connected_routes": len(successes),
            "success_rate": len(successes) / len(rows),
            "wilson_95ci": wilson(len(successes), len(rows)),
            "stage_contributions": {
                "stage_1": contributions.get(1, 0),
                "stage_2": contributions.get(2, 0),
                "stage_3": contributions.get(3, 0),
                "unresolved": len(rows) - len(successes),
            },
            "stage_inputs": {
                "stage_1": len(rows),
                "stage_2": len(stage2),
                "stage_3": len(stage3),
            },
            "logical_requests": {
                "by_stage": stage_requests,
                "total": total_requests,
                "mean_per_target": total_requests / len(rows),
                "successes_per_1000": len(successes) / total_requests * 1000.0,
            },
            "elapsed_seconds": {
                "by_stage_gpu_seconds": stage_elapsed,
                "total_gpu_seconds": sum(stage_elapsed.values()),
                "mean_per_target": sum(stage_elapsed.values()) / len(rows),
            },
            "mean_reactions_success": sum(reaction_counts) / len(reaction_counts),
        },
        "interpretation": manifest["analysis"]["boundary"],
        "next_stage": "Freeze the full-n5 cascade result, then proceed to the second-benchmark asset audit.",
    }
    frozen_json(args.output, summary)
    frozen_jsonl(args.per_target, rows)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--full-freeze-manifest", type=Path, required=True)
    freeze.add_argument("--stage1-summary", type=Path, required=True)
    freeze.add_argument("--stage1-per-target", type=Path, required=True)
    freeze.add_argument("--expected-full-freeze-sha256", required=True)
    freeze.add_argument("--expected-stage1-summary-sha256", required=True)
    freeze.add_argument("--expected-stage1-per-target-sha256", required=True)
    freeze.add_argument("--expected-records", type=int, default=10000)
    freeze.add_argument("--expected-stage1-successes", type=int, default=8400)
    freeze.add_argument("--expected-failures", type=int, default=1600)
    freeze.add_argument("--num-shards", type=int, default=4)
    freeze.add_argument("--repo-root", type=Path, required=True)
    freeze.add_argument("--output-dir", type=Path, required=True)
    freeze.set_defaults(func=command_freeze)

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--stage", type=int, choices=(2, 3), required=True)
    prepare.add_argument("--manifest", type=Path, required=True)
    prepare.add_argument("--shard-index", type=int, required=True)
    prepare.add_argument("--num-shards", type=int, default=4)
    prepare.add_argument("--source-summary", type=Path)
    prepare.add_argument("--source-execution-manifest", type=Path)
    prepare.add_argument("--repo-root", type=Path, required=True)
    prepare.add_argument("--output-targets", type=Path, required=True)
    prepare.add_argument("--output-manifest", type=Path, required=True)
    prepare.set_defaults(func=command_prepare)

    finalize = subparsers.add_parser("finalize")
    finalize.add_argument("--manifest", type=Path, required=True)
    finalize.add_argument("--execution-manifest", type=Path, required=True)
    finalize.add_argument("--raw-summary", type=Path)
    finalize.add_argument("--repo-root", type=Path, required=True)
    finalize.add_argument("--output", type=Path, required=True)
    finalize.set_defaults(func=command_finalize)

    combine = subparsers.add_parser("combine")
    combine.add_argument("--manifest", type=Path, required=True)
    combine.add_argument("--stage2-summary", type=Path, action="append", required=True)
    combine.add_argument("--stage3-summary", type=Path, action="append", required=True)
    combine.add_argument("--repo-root", type=Path, required=True)
    combine.add_argument("--output", type=Path, required=True)
    combine.add_argument("--per-target", type=Path, required=True)
    combine.set_defaults(func=command_combine)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
