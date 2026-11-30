#!/usr/bin/env python3
"""Freeze, execute, and compare Phase-20 paired fallback cascades."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import locked1000_reranker_ablation_protocol as common


PHASE19_MANIFEST_SCHEMA = "dgta-paroutes-simplified-policy-confirm-manifest-v1"
PHASE19_SUMMARY_SCHEMA = "dgta-paroutes-simplified-policy-confirm-summary-v1"
PHASE19_COMPARISON_SCHEMA = "dgta-paroutes-simplified-policy-confirm-comparison-v1"
MANIFEST_SCHEMA = "dgta-paroutes-simplified-cascade-manifest-v1"
EXECUTION_SCHEMA = "dgta-paroutes-simplified-cascade-execution-v1"
SUMMARY_SCHEMA = "dgta-paroutes-simplified-cascade-fallback-summary-v1"
COMPARISON_SCHEMA = "dgta-paroutes-simplified-cascade-comparison-v1"
RAW_SCHEMA = "dgta-syntheseus-retrostar-pilot-summary-v1"
CLAIM_POLICY = "POST_HOC_PAROUTES_CONFIRMATORY_CASCADE_EVALUATION"
MODES = ("original_learned_global", "simplified_generator_balanced")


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


def validate_phase19_summary(
    path: Path,
    mode: str,
    phase19_manifest_sha: str,
    target_ids: list[str],
) -> dict[str, Any]:
    document = common.load_json(path)
    common.require_equal("Phase-19 summary schema", document.get("schema"), PHASE19_SUMMARY_SCHEMA)
    common.require_equal("Phase-19 summary mode", document.get("mode"), mode)
    common.require_equal(
        "Phase-19 summary manifest", document["manifest"]["sha256"], phase19_manifest_sha
    )
    common.require_equal(
        "Phase-19 summary target order",
        [str(row["target_id"]) for row in document["targets"]],
        target_ids,
    )
    return document


def command_freeze(args: argparse.Namespace) -> None:
    expected_hashes = {
        "Phase-19 manifest": (args.phase19_manifest, args.expected_phase19_manifest_sha256),
        "Phase-19 comparison": (args.phase19_comparison, args.expected_phase19_comparison_sha256),
        "original summary": (args.original_summary, args.expected_original_summary_sha256),
        "simplified summary": (args.simplified_summary, args.expected_simplified_summary_sha256),
    }
    for label, (path, expected) in expected_hashes.items():
        common.require_equal(label + " SHA-256", sha256_file(path), expected.lower())

    phase19 = common.load_json(args.phase19_manifest)
    common.require_equal("Phase-19 manifest schema", phase19.get("schema"), PHASE19_MANIFEST_SCHEMA)
    common.validate_software(phase19, args.repo_root.resolve())
    comparison = common.load_json(args.phase19_comparison)
    common.require_equal(
        "Phase-19 comparison schema", comparison.get("schema"), PHASE19_COMPARISON_SCHEMA
    )
    common.require_equal("Phase-19 comparison records", comparison.get("records"), 500)
    common.require_equal(
        "comparison manifest hash", comparison["manifest"]["sha256"], sha256_file(args.phase19_manifest)
    )

    common.require_equal(
        "Phase-19 targets SHA-256",
        sha256_file(args.targets),
        phase19["assets"]["targets"]["sha256"],
    )
    targets = common.read_jsonl(args.targets)
    target_ids = [str(row["target_id"]) for row in targets]
    common.require_equal("Phase-19 target records", len(targets), 500)
    common.require_equal("unique Phase-19 targets", len(set(target_ids)), len(target_ids))

    phase19_sha = sha256_file(args.phase19_manifest)
    summaries = {
        "original_learned_global": validate_phase19_summary(
            args.original_summary, "original_learned_global", phase19_sha, target_ids
        ),
        "simplified_generator_balanced": validate_phase19_summary(
            args.simplified_summary,
            "simplified_generator_balanced",
            phase19_sha,
            target_ids,
        ),
    }
    common.require_equal(
        "comparison original summary hash",
        comparison["source_hashes"]["original_learned_global"],
        sha256_file(args.original_summary),
    )
    common.require_equal(
        "comparison simplified summary hash",
        comparison["source_hashes"]["simplified_generator_balanced"],
        sha256_file(args.simplified_summary),
    )

    failures = {
        mode: [
            str(row["target_id"])
            for row in summaries[mode]["targets"]
            if not bool(row.get("stock_connected", row.get("success", False)))
        ]
        for mode in MODES
    }
    failure_sets = {mode: set(values) for mode, values in failures.items()}
    intersection = failure_sets[MODES[0]] & failure_sets[MODES[1]]
    union = failure_sets[MODES[0]] | failure_sets[MODES[1]]
    common.require_equal("original failures", len(failures[MODES[0]]), args.expected_original_failures)
    common.require_equal(
        "simplified failures", len(failures[MODES[1]]), args.expected_simplified_failures
    )
    common.require_equal("failure intersection", len(intersection), args.expected_intersection)
    common.require_equal("failure union", len(union), args.expected_union)

    by_id = {str(row["target_id"]): row for row in targets}
    union_rows = [by_id[target_id] for target_id in target_ids if target_id in union]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    union_path = args.output_dir / "fallback_union_targets.jsonl"
    frozen_jsonl(union_path, union_rows)

    model_manifest = Path(phase19["assets"]["model_manifest"]["path"])
    stock = Path(phase19["assets"]["stock"]["path"])
    common.require_equal(
        "model manifest SHA-256",
        sha256_file(model_manifest),
        phase19["assets"]["model_manifest"]["sha256"],
    )
    common.require_equal("stock SHA-256", sha256_file(stock), phase19["assets"]["stock"]["sha256"])

    code_relpaths = [
        "experiments/weighted_astar_v1/ranking_policies.py",
        "experiments/weighted_astar_v1/single_step_expander.py",
        "experiments/weighted_astar_v1/syntheseus_adapter.py",
        "experiments/weighted_astar_v1/run_syntheseus_retrostar_smoke.py",
        "experiments/weighted_astar_v1/run_syntheseus_retrostar_pilot.py",
        "experiments/weighted_astar_v1/locked1000_reranker_ablation_protocol.py",
        "experiments/weighted_astar_v1/simplified_cascade_protocol.py",
        "experiments/weighted_astar_v1/run_simplified_cascade_fallback_shard.sh",
        "experiments/weighted_astar_v1/run_simplified_cascade_shard.sh",
    ]
    code: dict[str, Any] = {}
    for relative in code_relpaths:
        path = args.repo_root.resolve() / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        code[relative] = {"path": str(path), "sha256": sha256_file(path)}

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "claim_policy": CLAIM_POLICY,
        "purpose": (
            "Compare complete original and simplified three-stage cascades on the same "
            "Phase-19 Confirmatory-500 without changing Stage-1 or fallback policies."
        ),
        "phase19": {
            "manifest": {"path": str(args.phase19_manifest), "sha256": phase19_sha},
            "comparison": {
                "path": str(args.phase19_comparison),
                "sha256": sha256_file(args.phase19_comparison),
            },
            "targets": {"path": str(args.targets), "sha256": sha256_file(args.targets), "records": 500},
            "stage1_summaries": {
                MODES[0]: {"path": str(args.original_summary), "sha256": sha256_file(args.original_summary)},
                MODES[1]: {"path": str(args.simplified_summary), "sha256": sha256_file(args.simplified_summary)},
            },
        },
        "selection": {
            "policy": "source-order union of failures from the two frozen Phase-19 Stage-1 modes",
            "original_failures": len(failure_sets[MODES[0]]),
            "simplified_failures": len(failure_sets[MODES[1]]),
            "intersection_failures": len(intersection),
            "union_failures": len(union),
            "outcomes_used_only_to_select_predeclared_fallback_inputs": True,
            "fallback_tuning_after_selection": False,
        },
        "fallback_union_targets": {
            "path": str(union_path),
            "sha256": sha256_file(union_path),
            "records": len(union_rows),
        },
        "assets": {
            "stock": phase19["assets"]["stock"],
            "model_manifest": phase19["assets"]["model_manifest"],
        },
        "frozen_fallback": {
            "stage_2": fallback_config(2, phase19["assets"]["model_manifest"]["fingerprint"]),
            "stage_3": fallback_config(3, phase19["assets"]["model_manifest"]["fingerprint"]),
            "shards": 2,
            "sharing": (
                "Each deterministic target-level fallback result is computed once and "
                "reused when reconstructing both logical cascades."
            ),
        },
        "software": {"code": code},
        "analysis": {
            "primary_contrast": "simplified complete cascade minus original complete cascade",
            "statistics": "paired exact McNemar plus Wilson intervals",
            "efficiency": "logical per-method request totals; shared physical execution is also reported",
        },
    }
    output = args.output_dir / "manifest.json"
    frozen_json(output, manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


def load_manifest(path: Path, repo_root: Path) -> dict[str, Any]:
    manifest = common.load_json(path)
    common.require_equal("cascade manifest schema", manifest.get("schema"), MANIFEST_SCHEMA)
    common.validate_software(manifest, repo_root.resolve())
    union_path = Path(manifest["fallback_union_targets"]["path"])
    common.require_equal(
        "fallback union target SHA-256", sha256_file(union_path), manifest["fallback_union_targets"]["sha256"]
    )
    for asset in ("stock", "model_manifest"):
        record = manifest["assets"][asset]
        common.require_equal(asset + " SHA-256", sha256_file(Path(record["path"])), record["sha256"])
    return manifest


def command_prepare(args: argparse.Namespace) -> None:
    manifest = load_manifest(args.manifest, args.repo_root)
    common.require_equal("number of shards", args.num_shards, manifest["frozen_fallback"]["shards"])
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid shard index")
    union_rows = common.read_jsonl(Path(manifest["fallback_union_targets"]["path"]))
    if args.stage == 2:
        selected = [row for position, row in enumerate(union_rows) if position % args.num_shards == args.shard_index]
        source = manifest["phase19"]["stage1_summaries"]
    else:
        if args.source_summary is None or args.source_execution_manifest is None:
            raise ValueError("Stage 3 requires --source-summary and --source-execution-manifest")
        source_execution = common.load_json(args.source_execution_manifest)
        common.require_equal("source execution schema", source_execution.get("schema"), EXECUTION_SCHEMA)
        common.require_equal("source execution stage", source_execution.get("stage"), 2)
        common.require_equal("source shard", source_execution.get("shard_index"), args.shard_index)
        common.require_equal("source manifest hash", source_execution["manifest"]["sha256"], sha256_file(args.manifest))
        source_summary = common.load_json(args.source_summary)
        common.require_equal("source summary schema", source_summary.get("schema"), SUMMARY_SCHEMA)
        common.require_equal("source summary stage", source_summary.get("stage"), 2)
        common.require_equal(
            "source execution hash", source_summary["execution_manifest"]["sha256"], sha256_file(args.source_execution_manifest)
        )
        failures = {
            str(row["target_id"])
            for row in source_summary["targets"]
            if not bool(row.get("stock_connected", False))
        }
        by_id = {str(row["target_id"]): row for row in union_rows}
        selected = [by_id[target_id] for target_id in source_execution["selected_target_ids"] if target_id in failures]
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
    config = raw["run_config"]
    frozen = execution["frozen_config"]
    expected = {
        "algorithm": frozen["algorithm"],
        "value_function": frozen["value_function"],
        "model_call_limit": frozen["model_call_limit"],
        "time_limit_seconds": frozen["time_limit_seconds"],
        "branch_mode": frozen["branch_mode"],
        "probability_mode": frozen["probability_mode"],
        "seed": frozen["seed"],
        "targets_sha256": execution["input_targets"]["sha256"],
        "stock_sha256": manifest["assets"]["stock"]["sha256"],
        "manifest_fingerprint": manifest["assets"]["model_manifest"]["fingerprint"],
        "cache_namespace": frozen["expected_cache_namespace"],
        "runner_sha256": manifest["software"]["code"][
            "experiments/weighted_astar_v1/run_syntheseus_retrostar_pilot.py"
        ]["sha256"],
    }
    mismatches = {key: {"actual": config.get(key), "expected": value} for key, value in expected.items() if config.get(key) != value}
    if mismatches:
        raise RuntimeError(f"Raw fallback configuration mismatch: {mismatches}")
    common.require_equal("raw selected IDs", config["selected_target_ids"], execution["selected_target_ids"])
    common.require_equal("raw completed", raw["counts"]["completed"], len(execution["selected_target_ids"]))


def command_finalize(args: argparse.Namespace) -> None:
    manifest = load_manifest(args.manifest, args.repo_root)
    execution = common.load_json(args.execution_manifest)
    common.require_equal("execution schema", execution.get("schema"), EXECUTION_SCHEMA)
    common.require_equal("execution manifest hash", execution["manifest"]["sha256"], sha256_file(args.manifest))
    if execution["input_targets"]["records"] == 0:
        result = {
            "schema": SUMMARY_SCHEMA,
            "claim_policy": CLAIM_POLICY,
            "stage": execution["stage"],
            "execution_manifest": {"path": str(args.execution_manifest), "sha256": sha256_file(args.execution_manifest)},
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
        enriched.append({
            **row,
            "requests": int(detail["result"].get("syntheseus_model_calls") or 0),
            "detail": {"path": str(detail_path), "sha256": sha256_file(detail_path)},
        })
    result = {
        "schema": SUMMARY_SCHEMA,
        "claim_policy": CLAIM_POLICY,
        "stage": execution["stage"],
        "execution_manifest": {"path": str(args.execution_manifest), "sha256": sha256_file(args.execution_manifest)},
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


def merge_fallback_summaries(
    paths: list[Path], stage: int, manifest_sha: str
) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for path in paths:
        summary = common.load_json(path)
        common.require_equal("fallback summary schema", summary.get("schema"), SUMMARY_SCHEMA)
        common.require_equal("fallback summary stage", summary.get("stage"), stage)
        execution_path = Path(summary["execution_manifest"]["path"])
        common.require_equal("fallback execution hash", sha256_file(execution_path), summary["execution_manifest"]["sha256"])
        execution = common.load_json(execution_path)
        common.require_equal("fallback execution schema", execution.get("schema"), EXECUTION_SCHEMA)
        common.require_equal("fallback cascade manifest", execution["manifest"]["sha256"], manifest_sha)
        for row in summary["targets"]:
            target_id = str(row["target_id"])
            if target_id in merged:
                raise RuntimeError(f"Duplicate fallback target: {target_id}")
            merged[target_id] = row
    return merged


def reconstruct(
    stage1: dict[str, Any], stage2: dict[str, dict[str, Any]], stage3: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for source in stage1["targets"]:
        target_id = str(source["target_id"])
        stage1_success = bool(source.get("stock_connected", source.get("success", False)))
        requests = int(source["expansion_requests"])
        if stage1_success:
            rows[target_id] = {
                "success": True,
                "selected_stage": 1,
                "expansion_requests": requests,
                "stage_requests": {"stage_1": requests, "stage_2": 0, "stage_3": 0},
            }
            continue
        if target_id not in stage2:
            raise RuntimeError(f"Missing Stage-2 result for {target_id}")
        second = stage2[target_id]
        second_requests = int(second["requests"])
        requests += second_requests
        if bool(second.get("stock_connected", False)):
            rows[target_id] = {
                "success": True,
                "selected_stage": 2,
                "expansion_requests": requests,
                "stage_requests": {"stage_1": int(source["expansion_requests"]), "stage_2": second_requests, "stage_3": 0},
            }
            continue
        if target_id not in stage3:
            raise RuntimeError(f"Missing Stage-3 result for {target_id}")
        third = stage3[target_id]
        third_requests = int(third["requests"])
        requests += third_requests
        success = bool(third.get("stock_connected", False))
        rows[target_id] = {
            "success": success,
            "selected_stage": 3 if success else None,
            "expansion_requests": requests,
            "stage_requests": {
                "stage_1": int(source["expansion_requests"]),
                "stage_2": second_requests,
                "stage_3": third_requests,
            },
        }
    return rows


def cascade_summary(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    base = common.mode_summary(rows, mode)
    base["successes_by_selected_stage"] = {
        "stage_1": sum(row[mode]["selected_stage"] == 1 for row in rows),
        "stage_2": sum(row[mode]["selected_stage"] == 2 for row in rows),
        "stage_3": sum(row[mode]["selected_stage"] == 3 for row in rows),
    }
    base["attempts"] = {
        "stage_1": len(rows),
        "stage_2": sum(row[mode]["stage_requests"]["stage_2"] > 0 for row in rows),
        "stage_3": sum(row[mode]["stage_requests"]["stage_3"] > 0 for row in rows),
    }
    return base


def command_compare(args: argparse.Namespace) -> None:
    manifest = load_manifest(args.manifest, args.repo_root)
    manifest_sha = sha256_file(args.manifest)
    phase19_sha = manifest["phase19"]["manifest"]["sha256"]
    target_ids = [str(row["target_id"]) for row in common.read_jsonl(Path(manifest["phase19"]["targets"]["path"]))]
    stage1 = {
        mode: validate_phase19_summary(
            Path(manifest["phase19"]["stage1_summaries"][mode]["path"]), mode, phase19_sha, target_ids
        )
        for mode in MODES
    }
    stage2 = merge_fallback_summaries(args.stage2_summary, 2, manifest_sha)
    stage3 = merge_fallback_summaries(args.stage3_summary, 3, manifest_sha)
    expected_union = {
        str(row["target_id"]) for row in common.read_jsonl(Path(manifest["fallback_union_targets"]["path"]))
    }
    common.require_equal("Stage-2 union", set(stage2), expected_union)
    stage2_failures = {target_id for target_id, row in stage2.items() if not bool(row.get("stock_connected", False))}
    common.require_equal("Stage-3 failure coverage", set(stage3), stage2_failures)

    reconstructed = {mode: reconstruct(stage1[mode], stage2, stage3) for mode in MODES}
    rows = [
        {
            "target_id": target_id,
            MODES[0]: reconstructed[MODES[0]][target_id],
            MODES[1]: reconstructed[MODES[1]][target_id],
        }
        for target_id in target_ids
    ]
    physical_requests = sum(row["requests"] for row in stage2.values()) + sum(
        row["requests"] for row in stage3.values()
    )
    result = {
        "schema": COMPARISON_SCHEMA,
        "claim_policy": CLAIM_POLICY,
        "records": len(rows),
        "manifest": {"path": str(args.manifest), "sha256": manifest_sha},
        "source_hashes": {
            "stage2": [sha256_file(path) for path in args.stage2_summary],
            "stage3": [sha256_file(path) for path in args.stage3_summary],
        },
        "modes": {mode: cascade_summary(rows, mode) for mode in MODES},
        "pairwise": {
            "simplified_vs_original": common.pairwise(rows, MODES[1], MODES[0])
        },
        "shared_fallback_execution": {
            "stage2_targets": len(stage2),
            "stage3_targets": len(stage3),
            "physical_retrostar_requests": physical_requests,
            "note": "Physical fallback results are shared; each mode's logical total counts only stages it would invoke.",
        },
        "targets": rows,
        "interpretation": manifest["analysis"],
    }
    common.atomic_json(args.output, result)
    print(
        json.dumps(
            {key: result[key] for key in ("schema", "records", "modes", "pairwise", "shared_fallback_execution")},
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--phase19-manifest", type=Path, required=True)
    freeze.add_argument("--phase19-comparison", type=Path, required=True)
    freeze.add_argument("--targets", type=Path, required=True)
    freeze.add_argument("--original-summary", type=Path, required=True)
    freeze.add_argument("--simplified-summary", type=Path, required=True)
    freeze.add_argument("--expected-phase19-manifest-sha256", required=True)
    freeze.add_argument("--expected-phase19-comparison-sha256", required=True)
    freeze.add_argument("--expected-original-summary-sha256", required=True)
    freeze.add_argument("--expected-simplified-summary-sha256", required=True)
    freeze.add_argument("--expected-original-failures", type=int, default=130)
    freeze.add_argument("--expected-simplified-failures", type=int, default=102)
    freeze.add_argument("--expected-intersection", type=int, default=74)
    freeze.add_argument("--expected-union", type=int, default=158)
    freeze.add_argument("--repo-root", type=Path, required=True)
    freeze.add_argument("--output-dir", type=Path, required=True)
    freeze.set_defaults(func=command_freeze)

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--stage", type=int, choices=(2, 3), required=True)
    prepare.add_argument("--manifest", type=Path, required=True)
    prepare.add_argument("--shard-index", type=int, required=True)
    prepare.add_argument("--num-shards", type=int, default=2)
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

    compare = subparsers.add_parser("compare")
    compare.add_argument("--manifest", type=Path, required=True)
    compare.add_argument("--stage2-summary", type=Path, action="append", required=True)
    compare.add_argument("--stage3-summary", type=Path, action="append", required=True)
    compare.add_argument("--repo-root", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    compare.set_defaults(func=command_compare)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
