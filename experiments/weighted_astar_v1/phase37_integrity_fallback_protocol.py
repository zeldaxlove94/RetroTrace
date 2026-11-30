#!/usr/bin/env python3
"""Freeze, execute, and combine the Phase-37 filtered fallback cascade."""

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


STAGE1_SCHEMA = "dgta-phase36-integrity-confirmatory500-combined-v1"
STAGE1_CLAIM = "PHASE36_INTEGRITY_CORRECTED_CONFIRMATORY500_REEVALUATION"
MANIFEST_SCHEMA = "dgta-phase37-integrity-fallback-freeze-v1"
EXECUTION_SCHEMA = "dgta-phase37-integrity-fallback-execution-v1"
LOCKED_SCHEMA = "dgta-phase37-integrity-fallback-shard-v1"
COMBINED_SCHEMA = "dgta-phase37-integrity-cascade-summary-v1"
CLAIM_POLICY = "PHASE37_INTEGRITY_CORRECTED_CONFIRMATORY500_FALLBACK"
CACHE_POLICY = "phase37_integrity_per_stage_per_shard_cache"
RUNNER_SHA256 = "1c6785edd3511edcb8e83cff5c0b9c204ed5d10a1db2317109810c2a3b29f27e"
INTEGRITY_FILTER = {
    "name": "heavy_element_conservation",
    "version": 1,
    "rule": (
        "For every non-hydrogen element, the summed precursor atom count "
        "must be at least the product atom count."
    ),
    "interpretation": (
        "Necessary atom-source condition only; passing does not establish "
        "reaction feasibility or experimental validity."
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(value: dict[str, Any]) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def require(label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise RuntimeError(f"{label}: expected={expected!r}, actual={actual!r}")


def frozen_bytes(path: Path, payload: bytes) -> None:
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


def frozen_json(path: Path, value: Any) -> None:
    frozen_bytes(
        path,
        (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode(
            "utf-8"
        ),
    )


def frozen_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    frozen_bytes(
        path,
        b"".join(
            (json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
            for row in rows
        ),
    )


def wilson(successes: int, records: int) -> list[float]:
    if records <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    rate = successes / records
    denominator = 1.0 + z * z / records
    center = (rate + z * z / (2.0 * records)) / denominator
    radius = (
        z
        * math.sqrt(rate * (1.0 - rate) / records + z * z / (4.0 * records * records))
        / denominator
    )
    return [center - radius, center + radius]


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
    filtered_generation = {**generation, "candidate_integrity_filter": INTEGRITY_FILTER}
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
        "integrity_filter": INTEGRITY_FILTER,
        "legacy_generation": generation,
        "filtered_generation": filtered_generation,
        "legacy_cache_namespace": stable_hash(
            {"manifest_fingerprint": model_fingerprint, "generation": generation}
        ),
        "filtered_cache_namespace": stable_hash(
            {"manifest_fingerprint": model_fingerprint, "generation": filtered_generation}
        ),
    }


def code_relpaths() -> list[str]:
    return [
        "experiments/weighted_astar_v1/integrity_expander.py",
        "experiments/weighted_astar_v1/single_step_expander.py",
        "experiments/weighted_astar_v1/ranking_policies.py",
        "experiments/weighted_astar_v1/syntheseus_adapter.py",
        "experiments/weighted_astar_v1/run_syntheseus_retrostar_pilot.py",
        "experiments/weighted_astar_v1/run_phase37_integrity_fallback_wrapper.py",
        "experiments/weighted_astar_v1/phase37_integrity_fallback_protocol.py",
        "experiments/weighted_astar_v1/run_freeze_phase37_integrity_fallback.sh",
        "experiments/weighted_astar_v1/run_phase37_integrity_fallback_shard.sh",
        "experiments/weighted_astar_v1/run_phase37_integrity_fallback_gpu.sh",
        "experiments/weighted_astar_v1/combine_phase37_integrity_fallback.sh",
    ]


def validate_software(manifest: dict[str, Any], repo_root: Path) -> None:
    for relative, record in manifest["software"]["code"].items():
        path = repo_root / relative
        require(f"software path {relative}", str(path.resolve()), record["resolved_path"])
        require(f"software hash {relative}", sha256_file(path), record["sha256"])


def command_freeze(args: argparse.Namespace) -> None:
    require("Stage-1 summary SHA-256", sha256_file(args.stage1_summary), args.expected_stage1_sha256)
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
    stage1_rows = stage1["targets"]
    require("Stage-1 target order", [str(row["target_id"]) for row in stage1_rows], target_ids)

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

    failures = {
        str(row["target_id"]) for row in stage1_rows if not bool(row["success"])
    }
    require("Stage-1 failures", len(failures), args.expected_failures)
    failure_rows = [row for row in targets if str(row["target_id"]) in failures]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    failure_path = args.output_dir / "stage1_failure_targets.jsonl"
    frozen_jsonl(failure_path, failure_rows)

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
            "Evaluate the frozen two-stage Retro*-0 fallback only on the 204 failures "
            "of integrity-corrected Weighted A* without tuning fallback parameters."
        ),
        "sources": {
            "stage1_summary": {
                "path": str(args.stage1_summary),
                "sha256": sha256_file(args.stage1_summary),
            },
            "targets": {
                "path": str(args.targets),
                "sha256": sha256_file(args.targets),
                "records": len(targets),
            },
        },
        "selection": {
            "policy": "source-order failures from frozen Phase-36 Weighted A*",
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
        "frozen_fallback": {
            "stage_2": fallback_config(2, model_fingerprint),
            "stage_3": fallback_config(3, model_fingerprint),
            "num_shards": args.num_shards,
            "cache_policy": CACHE_POLICY,
            "execution": "Stage 3 runs only on Stage-2 failures in the same shard.",
        },
        "software": {"code": code},
        "analysis": {
            "primary": "integrity-corrected cascade success on fixed Confirmatory-500",
            "boundary": (
                "The cascade has up to three 100-request/300-second stage budgets and "
                "is not a same-budget replacement for the single-stage comparison."
            ),
        },
    }
    output = args.output_dir / "freeze_manifest.json"
    frozen_json(output, manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


def load_manifest(path: Path, repo_root: Path) -> dict[str, Any]:
    manifest = load_json(path)
    require("manifest schema", manifest.get("schema"), MANIFEST_SCHEMA)
    validate_software(manifest, repo_root.resolve())
    for record in (
        manifest["sources"]["stage1_summary"],
        manifest["sources"]["targets"],
        manifest["failure_targets"],
        manifest["assets"]["stock"],
        manifest["assets"]["model_manifest"],
    ):
        require(f"source hash {record['path']}", sha256_file(Path(record["path"])), record["sha256"])
    return manifest


def command_prepare(args: argparse.Namespace) -> None:
    manifest = load_manifest(args.manifest, args.repo_root)
    require("number of shards", args.num_shards, manifest["frozen_fallback"]["num_shards"])
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid shard index")
    failures = read_jsonl(Path(manifest["failure_targets"]["path"]))
    if args.stage == 2:
        selected = failures[args.shard_index :: args.num_shards]
        source = manifest["sources"]["stage1_summary"]
    else:
        if args.source_summary is None or args.source_execution_manifest is None:
            raise ValueError("Stage 3 requires the Stage-2 summary and execution manifest")
        execution2 = load_json(args.source_execution_manifest)
        summary2 = load_json(args.source_summary)
        require("Stage-2 execution schema", execution2.get("schema"), EXECUTION_SCHEMA)
        require("Stage-2 execution stage", execution2.get("stage"), 2)
        require("Stage-2 summary schema", summary2.get("schema"), LOCKED_SCHEMA)
        require("Stage-2 summary stage", summary2.get("stage"), 2)
        require("Stage-2 shard", execution2.get("shard_index"), args.shard_index)
        require("Stage-2 manifest", execution2["manifest"]["sha256"], sha256_file(args.manifest))
        require("Stage-2 execution hash", summary2["execution_manifest"]["sha256"], sha256_file(args.source_execution_manifest))
        failed_ids = {
            str(row["target_id"])
            for row in summary2["targets"]
            if not bool(row["stock_connected"])
        }
        by_id = {str(row["target_id"]): row for row in failures}
        selected = [
            by_id[target_id]
            for target_id in execution2["selected_target_ids"]
            if target_id in failed_ids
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
    stage = int(execution["stage"])
    require("raw schema", raw.get("schema"), f"dgta-phase37-integrity-fallback-stage{stage}-summary-v1")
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
    provenance = raw.get("phase37_integrity", {})
    require("provenance stage", provenance.get("stage"), stage)
    require("integrity filter", provenance.get("filter"), INTEGRITY_FILTER)
    require("filtered namespace", provenance.get("cache_namespace"), frozen["filtered_cache_namespace"])
    require("legacy namespace", provenance.get("legacy_raw_cache", {}).get("namespace"), frozen["legacy_cache_namespace"])
    require("legacy actions reused", provenance.get("legacy_raw_cache", {}).get("legacy_actions_reused"), False)


def empty_locked(execution: dict[str, Any], execution_path: Path) -> dict[str, Any]:
    return {
        "schema": LOCKED_SCHEMA,
        "claim_policy": CLAIM_POLICY,
        "stage": execution["stage"],
        "execution_manifest": {"path": str(execution_path), "sha256": sha256_file(execution_path)},
        "raw_summary": None,
        "counts": {"completed": 0, "search_success": 0, "stock_connected_route": 0},
        "totals": {"elapsed_seconds": 0.0, "syntheseus_model_calls": 0},
        "targets": [],
    }


def command_finalize(args: argparse.Namespace) -> None:
    manifest = load_manifest(args.manifest, args.repo_root)
    execution = load_json(args.execution_manifest)
    require("execution schema", execution.get("schema"), EXECUTION_SCHEMA)
    require("execution manifest", execution["manifest"]["sha256"], sha256_file(args.manifest))
    if execution["input_targets"]["records"] == 0:
        result = empty_locked(execution, args.execution_manifest)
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
        "execution_manifest": {
            "path": str(args.execution_manifest),
            "sha256": sha256_file(args.execution_manifest),
        },
        "raw_summary": {"path": str(args.raw_summary), "sha256": sha256_file(args.raw_summary)},
        "run_config": raw["run_config"],
        "phase37_integrity": raw["phase37_integrity"],
        "counts": raw["counts"],
        "rates": raw["rates"],
        "means": raw["means"],
        "totals": raw["totals"],
        "targets": targets,
    }
    frozen_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


def merge_locked(paths: list[Path], stage: int, manifest_path: Path, shards: int) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    seen: set[int] = set()
    manifest_sha = sha256_file(manifest_path)
    for path in paths:
        summary = load_json(path)
        require("locked schema", summary.get("schema"), LOCKED_SCHEMA)
        require("locked stage", summary.get("stage"), stage)
        execution_path = Path(summary["execution_manifest"]["path"])
        require("execution hash", sha256_file(execution_path), summary["execution_manifest"]["sha256"])
        execution = load_json(execution_path)
        require("execution schema", execution.get("schema"), EXECUTION_SCHEMA)
        require("execution stage", execution.get("stage"), stage)
        require("execution manifest", execution["manifest"]["sha256"], manifest_sha)
        require("execution shards", execution["num_shards"], shards)
        shard = int(execution["shard_index"])
        if shard in seen:
            raise RuntimeError(f"Duplicate Stage-{stage} shard: {shard}")
        seen.add(shard)
        require("summary order", [str(row["target_id"]) for row in summary["targets"]], execution["selected_target_ids"])
        for row in summary["targets"]:
            target_id = str(row["target_id"])
            if target_id in merged:
                raise RuntimeError(f"Duplicate fallback target: {target_id}")
            merged[target_id] = row
    require(f"Stage-{stage} shard coverage", seen, set(range(shards)))
    return merged


def reconstruct(source: dict[str, Any], stage2: dict[str, dict[str, Any]], stage3: dict[str, dict[str, Any]]) -> dict[str, Any]:
    target_id = str(source["target_id"])
    requests1 = int(source["expansion_requests"])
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
        raise RuntimeError(f"Missing Stage-2 result: {target_id}")
    second = stage2[target_id]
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
    if target_id not in stage3:
        raise RuntimeError(f"Missing Stage-3 result: {target_id}")
    third = stage3[target_id]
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
    stage1 = load_json(Path(manifest["sources"]["stage1_summary"]["path"]))
    stage1_rows = stage1["targets"]
    stage2 = merge_locked(args.stage2_summary, 2, args.manifest, shards)
    stage3 = merge_locked(args.stage3_summary, 3, args.manifest, shards)
    failure_ids = {str(row["target_id"]) for row in stage1_rows if not bool(row["success"])}
    require("Stage-2 failure coverage", set(stage2), failure_ids)
    stage2_failures = {target_id for target_id, row in stage2.items() if not bool(row["stock_connected"])}
    require("Stage-3 conditional coverage", set(stage3), stage2_failures)
    rows = [reconstruct(row, stage2, stage3) for row in stage1_rows]
    successes = [row for row in rows if row["success"]]
    contributions = Counter(row["selected_stage"] for row in successes)
    requests = {
        f"stage_{stage}": sum(row["stage_requests"][f"stage_{stage}"] for row in rows)
        for stage in (1, 2, 3)
    }
    elapsed = {
        f"stage_{stage}": sum(row["stage_elapsed_seconds"][f"stage_{stage}"] for row in rows)
        for stage in (1, 2, 3)
    }
    reaction_counts = [int(row["reaction_count"]) for row in successes]
    summary = {
        "schema": COMBINED_SCHEMA,
        "claim_policy": CLAIM_POLICY,
        "manifest": {"path": str(args.manifest), "sha256": sha256_file(args.manifest)},
        "sources": {
            "stage1": manifest["sources"]["stage1_summary"],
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
                "total": sum(requests.values()),
                "mean_per_target": sum(requests.values()) / len(rows),
                "successes_per_1000": len(successes) * 1000.0 / sum(requests.values()),
            },
            "elapsed_seconds": {
                "by_stage_gpu_seconds": elapsed,
                "total_gpu_seconds": sum(elapsed.values()),
                "mean_per_target": sum(elapsed.values()) / len(rows),
            },
            "mean_reactions_success": sum(reaction_counts) / len(reaction_counts),
        },
        "interpretation": manifest["analysis"]["boundary"],
    }
    frozen_json(args.output, summary)
    frozen_jsonl(args.per_target, rows)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--stage1-summary", type=Path, required=True)
    freeze.add_argument("--targets", type=Path, required=True)
    freeze.add_argument("--stock", type=Path, required=True)
    freeze.add_argument("--model-manifest", type=Path, required=True)
    freeze.add_argument("--expected-stage1-sha256", required=True)
    freeze.add_argument("--expected-records", type=int, default=500)
    freeze.add_argument("--expected-successes", type=int, default=296)
    freeze.add_argument("--expected-failures", type=int, default=204)
    freeze.add_argument("--num-shards", type=int, default=6)
    freeze.add_argument("--repo-root", type=Path, required=True)
    freeze.add_argument("--output-dir", type=Path, required=True)
    freeze.set_defaults(func=command_freeze)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--stage", type=int, choices=(2, 3), required=True)
    prepare.add_argument("--manifest", type=Path, required=True)
    prepare.add_argument("--shard-index", type=int, required=True)
    prepare.add_argument("--num-shards", type=int, default=6)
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
