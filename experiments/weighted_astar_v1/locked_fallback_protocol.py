#!/usr/bin/env python
"""Prepare and finalize locked PaRoutes fallback stages without changing search code."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


CLAIM_POLICY = "LOCKED_PAROUTES_N5_EVALUATION"
RAW_RETROSTAR_SCHEMA = "dgta-syntheseus-retrostar-pilot-summary-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def read_jsonl_with_bytes(path: Path) -> tuple[list[dict[str, Any]], list[bytes]]:
    rows: list[dict[str, Any]] = []
    lines: list[bytes] = []
    for raw in Path(path).read_bytes().splitlines():
        if not raw.strip():
            continue
        rows.append(json.loads(raw.decode("utf-8")))
        lines.append(raw + b"\n")
    if not rows:
        raise RuntimeError(f"No JSONL records: {path}")
    return rows, lines


def canonical_json_bytes(value: dict[str, Any]) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def write_frozen(path: Path, payload: bytes) -> None:
    path = Path(path)
    if path.exists():
        if path.read_bytes() != payload:
            raise RuntimeError(f"Frozen output differs from existing file: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def require_equal(label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise RuntimeError(f"{label} mismatch: actual={actual!r}, expected={expected!r}")


def verify_parent_lock(
    lock_path: Path,
    locked_targets_path: Path,
    wrapper_path: Path | None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[bytes], dict[str, Any]]:
    lock = read_json(lock_path)
    require_equal("lock schema", lock.get("schema"), "dgta-paroutes-locked-search-eval-v1")
    require_equal(
        "locked targets SHA-256",
        sha256_file(locked_targets_path),
        lock["assets"]["locked_targets"]["sha256"],
    )
    require_equal(
        "stock SHA-256",
        sha256_file(Path(lock["assets"]["stock"]["path"])),
        lock["assets"]["stock"]["sha256"],
    )
    require_equal(
        "model manifest SHA-256",
        sha256_file(Path(lock["assets"]["model_manifest"]["path"])),
        lock["assets"]["model_manifest"]["sha256"],
    )
    code_hashes: dict[str, Any] = {}
    for name, metadata in lock["software"]["code"].items():
        path = Path(metadata["path"])
        actual = sha256_file(path)
        require_equal(f"locked code {name}", actual, metadata["sha256"])
        code_hashes[name] = {"path": str(path), "sha256": actual}
    if wrapper_path is not None:
        code_hashes["locked_fallback_wrapper"] = {
            "path": str(wrapper_path),
            "sha256": sha256_file(wrapper_path),
        }
    code_hashes["locked_fallback_protocol"] = {
        "path": str(Path(__file__).resolve()),
        "sha256": sha256_file(Path(__file__).resolve()),
    }
    rows, lines = read_jsonl_with_bytes(locked_targets_path)
    require_equal(
        "locked target count",
        len(rows),
        int(lock["assets"]["locked_targets"]["records"]),
    )
    return lock, rows, lines, code_hashes


def frozen_stage_config(lock: dict[str, Any], stage: int) -> dict[str, Any]:
    key = "stage_2_on_failure" if stage == 2 else "stage_3_on_failure"
    config = dict(lock["frozen_pipeline"][key])
    config["seed"] = lock["frozen_pipeline"]["seed"]
    return config


def validate_stage1_summary(
    summary_path: Path,
    lock_path: Path,
    lock: dict[str, Any],
    locked_rows: list[dict[str, Any]],
    expected_parent_records: int,
) -> tuple[list[str], dict[str, Any]]:
    summary = read_json(summary_path)
    require_equal(
        "Stage-1 summary schema",
        summary.get("schema"),
        "dgta-weighted-astar-pilot-summary-v1",
    )
    require_equal("Stage-1 claim policy", summary.get("claim_policy"), CLAIM_POLICY)
    config = summary["run_config"]
    require_equal(
        "Stage-1 locked targets hash",
        config.get("targets_sha256"),
        lock["assets"]["locked_targets"]["sha256"],
    )
    require_equal(
        "Stage-1 stock hash",
        config.get("stock_sha256"),
        lock["assets"]["stock"]["sha256"],
    )
    require_equal(
        "Stage-1 model fingerprint",
        config.get("manifest_fingerprint"),
        lock["assets"]["model_manifest"]["fingerprint"],
    )
    require_equal(
        "Stage-1 runner hash",
        config.get("runner_sha256"),
        lock["software"]["code"][
            "experiments/weighted_astar_v1/run_weighted_astar_pilot.py"
        ]["sha256"],
    )
    require_equal(
        "Stage-1 search-core hash",
        config.get("search_core_sha256"),
        lock["software"]["code"][
            "experiments/weighted_astar_v1/weighted_astar.py"
        ]["sha256"],
    )
    require_equal(
        "Stage-1 lock hash",
        (config.get("lock_manifest") or {}).get("sha256"),
        sha256_file(lock_path),
    )
    num_shards = int(config["num_shards"])
    shard_index = int(config["shard_index"])
    expected_ids = [
        str(row["target_id"])
        for position, row in enumerate(locked_rows)
        if position % num_shards == shard_index
    ][:expected_parent_records]
    targets = list(summary["targets"])
    require_equal("Stage-1 completed records", len(targets), expected_parent_records)
    require_equal("Stage-1 summary completed", summary["counts"]["completed"], len(targets))
    actual_ids = [str(row["target_id"]) for row in targets]
    require_equal("Stage-1 deterministic target prefix", actual_ids, expected_ids)
    failures = [
        str(row["target_id"])
        for row in targets
        if not bool(row.get("stock_connected", row.get("success", False)))
    ]
    source = {
        "stage": 1,
        "path": str(summary_path),
        "sha256": sha256_file(summary_path),
        "records": len(targets),
        "failures": len(failures),
        "shard_index": shard_index,
        "num_shards": num_shards,
        "run_fingerprint": config.get("run_fingerprint"),
    }
    return failures, source


def validate_locked_fallback_summary(
    summary_path: Path,
    source_execution_manifest_path: Path,
    expected_source_stage: int,
) -> tuple[list[str], dict[str, Any]]:
    execution = read_json(source_execution_manifest_path)
    require_equal(
        "source execution manifest schema",
        execution.get("schema"),
        "dgta-paroutes-locked-fallback-execution-v1",
    )
    require_equal("source execution stage", execution.get("stage"), expected_source_stage)
    summary = read_json(summary_path)
    require_equal(
        "source locked fallback summary schema",
        summary.get("schema"),
        "dgta-paroutes-locked-fallback-summary-v1",
    )
    require_equal("source locked claim policy", summary.get("claim_policy"), CLAIM_POLICY)
    require_equal("source locked summary stage", summary.get("stage"), expected_source_stage)
    require_equal(
        "source execution manifest hash",
        summary["execution_manifest"]["sha256"],
        sha256_file(source_execution_manifest_path),
    )
    targets = list(summary["targets"])
    expected_ids = list(execution["selected_target_ids"])
    actual_ids = [str(row["target_id"]) for row in targets]
    require_equal("source fallback target order", actual_ids, expected_ids)
    require_equal("source fallback completed", summary["counts"]["completed"], len(expected_ids))
    failures = [
        str(row["target_id"])
        for row in targets
        if not bool(row.get("stock_connected", False))
    ]
    source = {
        "stage": expected_source_stage,
        "path": str(summary_path),
        "sha256": sha256_file(summary_path),
        "execution_manifest": {
            "path": str(source_execution_manifest_path),
            "sha256": sha256_file(source_execution_manifest_path),
        },
        "records": len(targets),
        "failures": len(failures),
        "shard_index": execution["shard_index"],
        "num_shards": execution["num_shards"],
    }
    return failures, source


def prepare(args: argparse.Namespace) -> None:
    if args.expected_source_summary_sha256 is not None:
        require_equal(
            "source summary SHA-256",
            sha256_file(args.source_summary),
            args.expected_source_summary_sha256.lower(),
        )
    lock, locked_rows, locked_lines, code_hashes = verify_parent_lock(
        args.lock_manifest, args.locked_targets, args.wrapper
    )
    if args.stage == 2:
        failures, source = validate_stage1_summary(
            args.source_summary,
            args.lock_manifest,
            lock,
            locked_rows,
            args.expected_parent_records,
        )
    else:
        if args.source_execution_manifest is None:
            raise ValueError("Stage 3 requires --source-execution-manifest")
        failures, source = validate_locked_fallback_summary(
            args.source_summary,
            args.source_execution_manifest,
            expected_source_stage=2,
        )
    failure_set = set(failures)
    if len(failure_set) != len(failures):
        raise RuntimeError("Duplicate failure target IDs")
    if args.expected_failures is not None:
        require_equal("preceding-stage failure count", len(failures), args.expected_failures)
    selected_rows: list[dict[str, Any]] = []
    selected_lines: list[bytes] = []
    for row, line in zip(locked_rows, locked_lines):
        if str(row["target_id"]) in failure_set:
            selected_rows.append(row)
            selected_lines.append(line)
    require_equal("selected fallback target count", len(selected_rows), len(failures))
    selected_ids = [str(row["target_id"]) for row in selected_rows]
    require_equal("fallback source-order selection", selected_ids, failures)
    targets_payload = b"".join(selected_lines)
    write_frozen(args.output_targets, targets_payload)
    config = frozen_stage_config(lock, args.stage)
    manifest = {
        "schema": "dgta-paroutes-locked-fallback-execution-v1",
        "claim_policy": CLAIM_POLICY,
        "stage": args.stage,
        "selection": "exact frozen-budget failures from the preceding stage",
        "parent_lock": {
            "path": str(args.lock_manifest),
            "sha256": sha256_file(args.lock_manifest),
            "locked_targets_sha256": lock["assets"]["locked_targets"]["sha256"],
        },
        "source": source,
        "input_targets": {
            "path": str(args.output_targets),
            "sha256": hashlib.sha256(targets_payload).hexdigest(),
            "records": len(selected_rows),
        },
        "selected_target_ids": selected_ids,
        "shard_index": source["shard_index"],
        "num_shards": source["num_shards"],
        "frozen_config": config,
        "assets": {
            "stock": lock["assets"]["stock"],
            "model_manifest": lock["assets"]["model_manifest"],
        },
        "verified_code": code_hashes,
        "raw_runner_claim_note": (
            "The frozen Retro*-0 runner retains its historical development-only label. "
            "This bracketing manifest and the finalized locked summary are authoritative."
        ),
    }
    write_frozen(args.output_manifest, canonical_json_bytes(manifest))
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


def validate_raw_config(
    execution: dict[str, Any], raw: dict[str, Any]
) -> None:
    require_equal("raw Retro*-0 schema", raw.get("schema"), RAW_RETROSTAR_SCHEMA)
    config = raw["run_config"]
    frozen = execution["frozen_config"]
    checks = {
        "algorithm": frozen["algorithm"],
        "value_function": frozen["value_function"],
        "model_call_limit": frozen["model_call_limit"],
        "time_limit_seconds": frozen["time_limit_seconds"],
        "branch_mode": frozen["branch_mode"],
        "probability_mode": frozen["probability_mode"],
        "seed": frozen["seed"],
        "targets_sha256": execution["input_targets"]["sha256"],
        "stock_sha256": execution["assets"]["stock"]["sha256"],
        "manifest_fingerprint": execution["assets"]["model_manifest"]["fingerprint"],
        "runner_sha256": execution["verified_code"][
            "experiments/weighted_astar_v1/run_syntheseus_retrostar_pilot.py"
        ]["sha256"],
    }
    for name, expected in checks.items():
        require_equal(f"raw Retro*-0 {name}", config.get(name), expected)
    targets = list(raw["targets"])
    require_equal("raw completed count", raw["counts"]["completed"], len(targets))
    require_equal(
        "raw target count",
        len(targets),
        int(execution["input_targets"]["records"]),
    )
    require_equal(
        "raw target order",
        [str(row["target_id"]) for row in targets],
        list(execution["selected_target_ids"]),
    )


def finalize(args: argparse.Namespace) -> None:
    execution = read_json(args.execution_manifest)
    require_equal(
        "execution manifest schema",
        execution.get("schema"),
        "dgta-paroutes-locked-fallback-execution-v1",
    )
    raw = read_json(args.raw_summary)
    validate_raw_config(execution, raw)
    summary = {
        "schema": "dgta-paroutes-locked-fallback-summary-v1",
        "claim_policy": CLAIM_POLICY,
        "stage": execution["stage"],
        "execution_manifest": {
            "path": str(args.execution_manifest),
            "sha256": sha256_file(args.execution_manifest),
        },
        "raw_summary": {
            "path": str(args.raw_summary),
            "sha256": sha256_file(args.raw_summary),
            "schema": raw.get("schema"),
            "historical_claim_policy": raw.get("claim_policy"),
        },
        "run_config": raw["run_config"],
        "counts": raw["counts"],
        "rates": raw["rates"],
        "means": raw["means"],
        "totals": raw["totals"],
        "targets": raw["targets"],
        "interpretation": (
            "Only stock_connected_route is counted as success. Targets not stock-connected "
            "are the deterministic input to the next frozen fallback stage."
        ),
    }
    write_frozen(args.output, canonical_json_bytes(summary))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def finalize_empty(args: argparse.Namespace) -> None:
    execution = read_json(args.execution_manifest)
    require_equal(
        "execution manifest schema",
        execution.get("schema"),
        "dgta-paroutes-locked-fallback-execution-v1",
    )
    require_equal("empty fallback input count", execution["input_targets"]["records"], 0)
    summary = {
        "schema": "dgta-paroutes-locked-fallback-summary-v1",
        "claim_policy": CLAIM_POLICY,
        "stage": execution["stage"],
        "execution_manifest": {
            "path": str(args.execution_manifest),
            "sha256": sha256_file(args.execution_manifest),
        },
        "raw_summary": None,
        "run_config": execution["frozen_config"],
        "counts": {
            "completed": 0,
            "search_success": 0,
            "stock_connected_route": 0,
        },
        "rates": {"search_success": 0.0, "stock_connected_route": 0.0},
        "means": {
            "elapsed_seconds": None,
            "route_reactions": None,
            "route_policy_cost": None,
        },
        "totals": {
            "elapsed_seconds": 0.0,
            "syntheseus_model_calls": 0,
            "dgta_model_calls": 0,
            "dgta_persistent_cache_hits": 0,
        },
        "targets": [],
        "interpretation": "No preceding-stage failures remained for this shard.",
    }
    write_frozen(args.output, canonical_json_bytes(summary))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--stage", type=int, choices=(2, 3), required=True)
    prepare_parser.add_argument("--lock-manifest", type=Path, required=True)
    prepare_parser.add_argument("--locked-targets", type=Path, required=True)
    prepare_parser.add_argument("--source-summary", type=Path, required=True)
    prepare_parser.add_argument("--source-execution-manifest", type=Path)
    prepare_parser.add_argument("--expected-parent-records", type=int, default=250)
    prepare_parser.add_argument("--expected-failures", type=int)
    prepare_parser.add_argument("--expected-source-summary-sha256")
    prepare_parser.add_argument("--output-targets", type=Path, required=True)
    prepare_parser.add_argument("--output-manifest", type=Path, required=True)
    prepare_parser.add_argument("--wrapper", type=Path)

    finalize_parser = subparsers.add_parser("finalize")
    finalize_parser.add_argument("--execution-manifest", type=Path, required=True)
    finalize_parser.add_argument("--raw-summary", type=Path, required=True)
    finalize_parser.add_argument("--output", type=Path, required=True)

    empty_parser = subparsers.add_parser("finalize-empty")
    empty_parser.add_argument("--execution-manifest", type=Path, required=True)
    empty_parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "prepare":
        prepare(args)
    elif args.command == "finalize":
        finalize(args)
    else:
        finalize_empty(args)


if __name__ == "__main__":
    main()

