#!/usr/bin/env python3
"""Freeze, execute, and combine the Phase-39 full-n5 filtered fallback."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import phase37_integrity_fallback_protocol as base


STAGE1_SCHEMA = "dgta-phase38-integrity-full-n5-stage1-summary-v1"
STAGE1_CLAIM = "PHASE36_INTEGRITY_CORRECTED_PAROUTES_N5_FINAL"
MANIFEST_SCHEMA = "dgta-phase39-integrity-full-n5-fallback-freeze-v1"
EXECUTION_SCHEMA = "dgta-phase39-integrity-full-n5-fallback-execution-v1"
LOCKED_SCHEMA = "dgta-phase39-integrity-full-n5-fallback-shard-v1"
COMBINED_SCHEMA = "dgta-phase39-integrity-full-n5-cascade-summary-v1"
CLAIM_POLICY = "PHASE39_INTEGRITY_CORRECTED_PAROUTES_N5_FALLBACK"
CACHE_POLICY = "phase39_integrity_per_stage_per_shard_cache"
RUNNER_SHA256 = base.RUNNER_SHA256
INTEGRITY_FILTER = base.INTEGRITY_FILTER

base.STAGE1_SCHEMA = STAGE1_SCHEMA
base.STAGE1_CLAIM = STAGE1_CLAIM
base.MANIFEST_SCHEMA = MANIFEST_SCHEMA
base.EXECUTION_SCHEMA = EXECUTION_SCHEMA
base.LOCKED_SCHEMA = LOCKED_SCHEMA
base.COMBINED_SCHEMA = COMBINED_SCHEMA
base.CLAIM_POLICY = CLAIM_POLICY
base.CACHE_POLICY = CACHE_POLICY

sha256_file = base.sha256_file
stable_hash = base.stable_hash
load_json = base.load_json
read_jsonl = base.read_jsonl
require = base.require
frozen_json = base.frozen_json
frozen_jsonl = base.frozen_jsonl
wilson = base.wilson
fallback_config = base.fallback_config


def code_relpaths() -> list[str]:
    return [
        "experiments/weighted_astar_v1/integrity_expander.py",
        "experiments/weighted_astar_v1/single_step_expander.py",
        "experiments/weighted_astar_v1/ranking_policies.py",
        "experiments/weighted_astar_v1/syntheseus_adapter.py",
        "experiments/weighted_astar_v1/run_syntheseus_retrostar_pilot.py",
        "experiments/weighted_astar_v1/phase37_integrity_fallback_protocol.py",
        "experiments/weighted_astar_v1/prepare_phase39_legacy_cache_union.py",
        "experiments/weighted_astar_v1/run_phase39_integrity_fallback_wrapper.py",
        "experiments/weighted_astar_v1/phase39_integrity_full_n5_fallback_protocol.py",
        "experiments/weighted_astar_v1/run_freeze_phase39_integrity_full_n5_fallback.sh",
        "experiments/weighted_astar_v1/run_phase39_integrity_full_n5_fallback_shard.sh",
        "experiments/weighted_astar_v1/run_phase39_integrity_full_n5_fallback_gpu.sh",
        "experiments/weighted_astar_v1/combine_phase39_integrity_full_n5_fallback.sh",
    ]


base.code_relpaths = code_relpaths
_base_load_manifest = base.load_manifest


def load_manifest(path: Path, repo_root: Path) -> dict[str, Any]:
    manifest = _base_load_manifest(path, repo_root)
    extra_records = [manifest["sources"]["stage1_per_target"]]
    for stage in (2, 3):
        extra_records.append(manifest["legacy_raw_cache"][f"stage_{stage}"]["union_manifest"])
    for record in extra_records:
        require(f"source hash {record['path']}", sha256_file(Path(record["path"])), record["sha256"])
    for stage in (2, 3):
        cache_record = manifest["legacy_raw_cache"][f"stage_{stage}"]
        union = load_json(Path(cache_record["union_manifest"]["path"]))
        require("legacy union stage", union["stage"], stage)
        require(
            "legacy union namespace",
            union["legacy_cache_namespace"],
            manifest["frozen_fallback"][f"stage_{stage}"]["legacy_cache_namespace"],
        )
        require("legacy union root", union["output_root"], cache_record["output_root"])
        if not Path(cache_record["output_root"]).is_dir():
            raise RuntimeError(f"Missing legacy cache union: {cache_record['output_root']}")
    return manifest


base.load_manifest = load_manifest


def command_freeze(args: argparse.Namespace) -> None:
    require("Stage-1 summary SHA-256", sha256_file(args.stage1_summary), args.expected_stage1_sha256)
    require(
        "Stage-1 per-target SHA-256",
        sha256_file(args.stage1_per_target),
        args.expected_stage1_per_target_sha256,
    )
    stage1 = load_json(args.stage1_summary)
    require("Stage-1 schema", stage1.get("schema"), STAGE1_SCHEMA)
    require("Stage-1 claim", stage1.get("claim_policy"), STAGE1_CLAIM)
    require("Stage-1 records", stage1["results"]["records"], args.expected_records)
    require(
        "Stage-1 successes",
        stage1["results"]["heavy_element_conserved_stock_connected_routes"],
        args.expected_successes,
    )

    targets = read_jsonl(args.targets)
    target_ids = [str(row["target_id"]) for row in targets]
    require("target records", len(targets), args.expected_records)
    require("unique targets", len(set(target_ids)), len(target_ids))
    require("targets SHA-256", sha256_file(args.targets), stage1["sources"]["targets"]["sha256"])
    stage1_rows = read_jsonl(args.stage1_per_target)
    require("Stage-1 per-target records", len(stage1_rows), args.expected_records)
    require("Stage-1 target order", [str(row["target_id"]) for row in stage1_rows], target_ids)
    require("unique Stage-1 IDs", len({str(row["target_id"]) for row in stage1_rows}), len(stage1_rows))
    require(
        "per-target successes",
        sum(bool(row["success"]) for row in stage1_rows),
        args.expected_successes,
    )
    require(
        "per-target request total",
        sum(int(row["logical_requests"]) for row in stage1_rows),
        stage1["results"]["logical_requests"]["total"],
    )

    stock_sha = sha256_file(args.stock)
    model_sha = sha256_file(args.model_manifest)
    config = stage1["configuration"]
    require("Stage-1 stock SHA-256", config["stock_sha256"], stock_sha)
    require("Stage-1 model manifest SHA-256", config["model_manifest_sha256"], model_sha)
    model_manifest = load_json(args.model_manifest)
    model_fingerprint = model_manifest.get("fingerprint")
    if not isinstance(model_fingerprint, str):
        raise RuntimeError("Model manifest lacks fingerprint")
    require("Stage-1 model fingerprint", config["manifest_fingerprint"], model_fingerprint)

    failures = {str(row["target_id"]) for row in stage1_rows if not bool(row["success"])}
    require("Stage-1 failures", len(failures), args.expected_failures)
    failure_rows = [row for row in targets if str(row["target_id"]) in failures]
    require("failure target records", len(failure_rows), args.expected_failures)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    failure_path = args.output_dir / "stage1_failure_targets.jsonl"
    frozen_jsonl(failure_path, failure_rows)

    unions = {}
    for stage, path in ((2, args.stage2_union_manifest), (3, args.stage3_union_manifest)):
        union = load_json(path)
        require("legacy union schema", union.get("schema"), "dgta-phase39-legacy-raw-cache-union-v1")
        require("legacy union stage", union.get("stage"), stage)
        require("legacy union model SHA-256", union["model_manifest"]["sha256"], model_sha)
        require("legacy union model fingerprint", union["model_manifest"]["fingerprint"], model_fingerprint)
        expected_namespace = fallback_config(stage, model_fingerprint)["legacy_cache_namespace"]
        require("legacy union namespace", union["legacy_cache_namespace"], expected_namespace)
        unions[f"stage_{stage}"] = {
            "output_root": union["output_root"],
            "unique_json_files": union["unique_json_files"],
            "tree_sha256": union["tree_sha256"],
            "union_manifest": {"path": str(path), "sha256": sha256_file(path)},
        }

    code = {}
    for relative in code_relpaths():
        path = (args.repo_root / relative).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        code[relative] = {
            "path": relative,
            "resolved_path": str(path),
            "sha256": sha256_file(path),
        }
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "claim_policy": CLAIM_POLICY,
        "purpose": (
            "Evaluate the frozen Phase-37 two-stage filtered Retro*-0 fallback only on "
            f"the {args.expected_failures} failures of the Phase-38 full-n5 Stage 1."
        ),
        "sources": {
            "stage1_summary": {"path": str(args.stage1_summary), "sha256": sha256_file(args.stage1_summary)},
            "stage1_per_target": {
                "path": str(args.stage1_per_target),
                "sha256": sha256_file(args.stage1_per_target),
            },
            "targets": {"path": str(args.targets), "sha256": sha256_file(args.targets), "records": len(targets)},
        },
        "selection": {
            "policy": "source-order failures from frozen Phase-38 full-n5 Stage 1",
            "stage1_successes": args.expected_successes,
            "stage1_failures": len(failure_rows),
            "fallback_tuning_after_selection": False,
        },
        "failure_targets": {
            "path": str(failure_path),
            "sha256": sha256_file(failure_path),
            "records": len(failure_rows),
        },
        "assets": {
            "stock": {"path": str(args.stock), "sha256": stock_sha},
            "model_manifest": {
                "path": str(args.model_manifest),
                "sha256": model_sha,
                "fingerprint": model_fingerprint,
            },
        },
        "legacy_raw_cache": unions,
        "frozen_fallback": {
            "stage_2": fallback_config(2, model_fingerprint),
            "stage_3": fallback_config(3, model_fingerprint),
            "num_shards": args.num_shards,
            "cache_policy": CACHE_POLICY,
            "execution": "Stage 3 runs only on Stage-2 failures in the same shard.",
        },
        "software": {"code": code},
        "analysis": {
            "primary": "integrity-corrected cascade coverage on all 10,000 PaRoutes n5 targets",
            "boundary": (
                "The cascade has up to three 100-request/300-second stage budgets and "
                "is a coverage result, not a same-budget replacement for single-stage comparisons."
            ),
        },
    }
    frozen_json(args.output_dir / "freeze_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


def validate_raw(execution: dict[str, Any], raw: dict[str, Any], manifest: dict[str, Any]) -> None:
    stage = int(execution["stage"])
    require("raw schema", raw.get("schema"), f"dgta-phase39-integrity-fallback-stage{stage}-summary-v1")
    require("raw claim", raw.get("claim_policy"), CLAIM_POLICY)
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
        "cache_namespace": frozen["filtered_cache_namespace"],
        "cache_policy": CACHE_POLICY,
        "claim_policy": CLAIM_POLICY,
        "runner_sha256": RUNNER_SHA256,
    }
    mismatches = {
        key: {"actual": config.get(key), "expected": value}
        for key, value in expected.items()
        if config.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"Raw fallback configuration mismatch: {mismatches}")
    require("raw selected IDs", config["selected_target_ids"], execution["selected_target_ids"])
    require("raw completed", raw["counts"]["completed"], len(execution["selected_target_ids"]))
    require("raw over-limit", raw["counts"]["targets_over_request_limit"], 0)
    provenance = raw.get("phase39_integrity", {})
    require("provenance stage", provenance.get("stage"), stage)
    require("integrity filter", provenance.get("filter"), INTEGRITY_FILTER)
    require("filtered namespace", provenance.get("cache_namespace"), frozen["filtered_cache_namespace"])
    require(
        "legacy namespace",
        provenance.get("legacy_raw_cache", {}).get("namespace"),
        frozen["legacy_cache_namespace"],
    )
    require("legacy actions reused", provenance.get("legacy_raw_cache", {}).get("legacy_actions_reused"), False)
    require(
        "legacy union root",
        provenance.get("legacy_raw_cache", {}).get("path"),
        manifest["legacy_raw_cache"][f"stage_{stage}"]["output_root"],
    )


def command_finalize(args: argparse.Namespace) -> None:
    manifest = load_manifest(args.manifest, args.repo_root)
    execution = load_json(args.execution_manifest)
    require("execution schema", execution.get("schema"), EXECUTION_SCHEMA)
    require("execution manifest", execution["manifest"]["sha256"], sha256_file(args.manifest))
    if execution["input_targets"]["records"] == 0:
        result = base.empty_locked(execution, args.execution_manifest)
        frozen_json(args.output, result)
        print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
        return
    if args.raw_summary is None:
        raise ValueError("Non-empty execution requires --raw-summary")
    raw = load_json(args.raw_summary)
    validate_raw(execution, raw, manifest)
    targets = []
    for row in raw["targets"]:
        requests = int(row.get("syntheseus_model_calls") or 0)
        if requests > 100:
            raise RuntimeError(f"Request limit exceeded for {row['target_id']}: {requests}")
        targets.append({**row, "requests": requests})
    require("locked target order", [str(row["target_id"]) for row in targets], execution["selected_target_ids"])
    result = {
        "schema": LOCKED_SCHEMA,
        "claim_policy": CLAIM_POLICY,
        "stage": execution["stage"],
        "execution_manifest": {"path": str(args.execution_manifest), "sha256": sha256_file(args.execution_manifest)},
        "raw_summary": {"path": str(args.raw_summary), "sha256": sha256_file(args.raw_summary)},
        "run_config": raw["run_config"],
        "phase39_integrity": raw["phase39_integrity"],
        "counts": raw["counts"],
        "rates": raw["rates"],
        "means": raw["means"],
        "totals": raw["totals"],
        "targets": targets,
    }
    frozen_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


def command_prepare(args: argparse.Namespace) -> None:
    base.command_prepare(args)


def reconstruct(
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
    second = stage2.get(target_id)
    if second is None:
        raise RuntimeError(f"Missing Stage-2 result: {target_id}")
    requests2 = int(second["requests"])
    elapsed2 = float(second["elapsed_seconds"])
    if bool(second["stock_connected"]):
        return {
            "target_id": target_id,
            "success": True,
            "selected_stage": 2,
            "reaction_count": second.get("reaction_count"),
            "stage_requests": {"stage_1": requests1, "stage_2": requests2, "stage_3": 0},
            "stage_elapsed_seconds": {"stage_1": elapsed1, "stage_2": elapsed2, "stage_3": 0.0},
        }
    third = stage3.get(target_id)
    if third is None:
        raise RuntimeError(f"Missing Stage-3 result: {target_id}")
    requests3 = int(third["requests"])
    elapsed3 = float(third["elapsed_seconds"])
    success = bool(third["stock_connected"])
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
    shards = int(manifest["frozen_fallback"]["num_shards"])
    require("Stage-2 summary count", len(args.stage2_summary), shards)
    require("Stage-3 summary count", len(args.stage3_summary), shards)
    targets = read_jsonl(Path(manifest["sources"]["targets"]["path"]))
    stage1_rows = read_jsonl(Path(manifest["sources"]["stage1_per_target"]["path"]))
    require("Stage-1 target order", [str(row["target_id"]) for row in stage1_rows], [str(row["target_id"]) for row in targets])
    stage2 = base.merge_locked(args.stage2_summary, 2, args.manifest, shards)
    stage3 = base.merge_locked(args.stage3_summary, 3, args.manifest, shards)
    failure_ids = {str(row["target_id"]) for row in stage1_rows if not bool(row["success"])}
    require("Stage-2 failure coverage", set(stage2), failure_ids)
    stage2_failures = {target_id for target_id, row in stage2.items() if not bool(row["stock_connected"])}
    require("Stage-3 conditional coverage", set(stage3), stage2_failures)

    rows = [reconstruct(row, stage2, stage3) for row in stage1_rows]
    successes = [row for row in rows if row["success"]]
    contributions = Counter(row["selected_stage"] for row in successes)
    requests = {
        f"stage_{stage}": sum(int(row["stage_requests"][f"stage_{stage}"]) for row in rows)
        for stage in (1, 2, 3)
    }
    elapsed = {
        f"stage_{stage}": sum(float(row["stage_elapsed_seconds"][f"stage_{stage}"]) for row in rows)
        for stage in (1, 2, 3)
    }
    reaction_counts = [float(row["reaction_count"]) for row in successes if row["reaction_count"] is not None]
    require("successful reaction counts", len(reaction_counts), len(successes))
    total_requests = sum(requests.values())
    total_elapsed = sum(elapsed.values())
    summary = {
        "schema": COMBINED_SCHEMA,
        "claim_policy": CLAIM_POLICY,
        "manifest": {"path": str(args.manifest), "sha256": sha256_file(args.manifest)},
        "sources": {
            "stage1_summary": manifest["sources"]["stage1_summary"],
            "stage1_per_target": manifest["sources"]["stage1_per_target"],
            "stage2": [{"path": str(path), "sha256": sha256_file(path)} for path in args.stage2_summary],
            "stage3": [{"path": str(path), "sha256": sha256_file(path)} for path in args.stage3_summary],
        },
        "configuration": manifest["frozen_fallback"],
        "results": {
            "records": len(rows),
            "heavy_element_conserved_stock_connected_routes": len(successes),
            "success_rate": len(successes) / len(rows),
            "wilson_95ci": wilson(len(successes), len(rows)),
            "stage_contributions": {
                "stage_1": contributions.get(1, 0),
                "stage_2": contributions.get(2, 0),
                "stage_3": contributions.get(3, 0),
                "unresolved": len(rows) - len(successes),
            },
            "stage_inputs": {"stage_1": len(rows), "stage_2": len(stage2), "stage_3": len(stage3)},
            "logical_requests": {
                "by_stage": requests,
                "total": total_requests,
                "mean_per_target": total_requests / len(rows),
                "successes_per_1000": len(successes) * 1000.0 / total_requests,
            },
            "elapsed_seconds": {
                "by_stage_gpu_seconds": elapsed,
                "total_gpu_seconds": total_elapsed,
                "mean_per_target": total_elapsed / len(rows),
            },
            "mean_reactions_success": sum(reaction_counts) / len(reaction_counts),
        },
        "interpretation": manifest["analysis"]["boundary"],
        "next_stage": "Freeze the full-n5 cascade result before rebuilding ChEMBL and case-study outputs.",
    }
    frozen_json(args.output, summary)
    frozen_jsonl(args.per_target, rows)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--stage1-summary", type=Path, required=True)
    freeze.add_argument("--stage1-per-target", type=Path, required=True)
    freeze.add_argument("--targets", type=Path, required=True)
    freeze.add_argument("--stock", type=Path, required=True)
    freeze.add_argument("--model-manifest", type=Path, required=True)
    freeze.add_argument("--stage2-union-manifest", type=Path, required=True)
    freeze.add_argument("--stage3-union-manifest", type=Path, required=True)
    freeze.add_argument("--expected-stage1-sha256", required=True)
    freeze.add_argument("--expected-stage1-per-target-sha256", required=True)
    freeze.add_argument("--expected-records", type=int, default=10000)
    freeze.add_argument("--expected-successes", type=int, default=6851)
    freeze.add_argument("--expected-failures", type=int, default=3149)
    freeze.add_argument("--num-shards", type=int, default=12)
    freeze.add_argument("--repo-root", type=Path, required=True)
    freeze.add_argument("--output-dir", type=Path, required=True)
    freeze.set_defaults(func=command_freeze)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--stage", type=int, choices=(2, 3), required=True)
    prepare.add_argument("--manifest", type=Path, required=True)
    prepare.add_argument("--shard-index", type=int, required=True)
    prepare.add_argument("--num-shards", type=int, default=12)
    prepare.add_argument("--source-summary", type=Path)
    prepare.add_argument("--source-execution-manifest", type=Path)
    prepare.add_argument("--repo-root", type=Path, required=True)
    prepare.add_argument("--output-targets", type=Path, required=True)
    prepare.add_argument("--output-manifest", type=Path, required=True)
    prepare.set_defaults(func=command_prepare)
    finalize = commands.add_parser("finalize")
    finalize.add_argument("--manifest", type=Path, required=True)
    finalize.add_argument("--execution-manifest", type=Path, required=True)
    finalize.add_argument("--raw-summary", type=Path)
    finalize.add_argument("--repo-root", type=Path, required=True)
    finalize.add_argument("--output", type=Path, required=True)
    finalize.set_defaults(func=command_finalize)
    combine = commands.add_parser("combine")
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
