#!/usr/bin/env python3
"""Freeze an outcome-independent second PaRoutes n5 cohort of 500 targets."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


PARENT_SCHEMA = "dgta-paroutes-locked-search-eval-v1"
EXPECTED_PARENT_RECORDS = 9950
CONFIRMATORY_OFFSET = 500
CONFIRMATORY_RECORDS = 500


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def read_jsonl_bytes(path: Path) -> tuple[list[dict[str, Any]], list[bytes]]:
    rows: list[dict[str, Any]] = []
    lines: list[bytes] = []
    for raw in Path(path).read_bytes().splitlines():
        if not raw.strip():
            continue
        row = json.loads(raw.decode("utf-8"))
        if not isinstance(row, dict):
            raise ValueError(f"Expected JSON object in {path}")
        rows.append(row)
        lines.append(raw + b"\n")
    return rows, lines


def require_equal(label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise RuntimeError(f"{label} mismatch: actual={actual!r}, expected={expected!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-lock", type=Path, required=True)
    parser.add_argument("--parent-locked-targets", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-parent-lock-sha256", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    parent_lock_sha = sha256_file(args.parent_lock)
    require_equal(
        "parent lock SHA-256",
        parent_lock_sha,
        args.expected_parent_lock_sha256.lower(),
    )
    parent = read_json(args.parent_lock)
    require_equal("parent schema", parent.get("schema"), PARENT_SCHEMA)
    require_equal(
        "parent locked target SHA-256",
        sha256_file(args.parent_locked_targets),
        parent["assets"]["locked_targets"]["sha256"],
    )
    rows, lines = read_jsonl_bytes(args.parent_locked_targets)
    require_equal("parent locked target records", len(rows), EXPECTED_PARENT_RECORDS)
    require_equal(
        "parent manifest target records",
        int(parent["assets"]["locked_targets"]["records"]),
        EXPECTED_PARENT_RECORDS,
    )
    ids = [str(row["target_id"]) for row in rows]
    require_equal("unique parent target IDs", len(set(ids)), len(ids))

    stop = CONFIRMATORY_OFFSET + CONFIRMATORY_RECORDS
    pilot_ids = ids[:CONFIRMATORY_OFFSET]
    selected_rows = rows[CONFIRMATORY_OFFSET:stop]
    selected_lines = lines[CONFIRMATORY_OFFSET:stop]
    selected_ids = [str(row["target_id"]) for row in selected_rows]
    require_equal("confirmatory target count", len(selected_rows), CONFIRMATORY_RECORDS)
    require_equal("pilot/confirmatory overlap", set(pilot_ids) & set(selected_ids), set())
    require_equal("unique confirmatory target IDs", len(set(selected_ids)), len(selected_ids))

    for name, metadata in parent["software"]["code"].items():
        require_equal(
            f"frozen code {name}",
            sha256_file(Path(metadata["path"])),
            metadata["sha256"],
        )
    require_equal(
        "stock SHA-256",
        sha256_file(Path(parent["assets"]["stock"]["path"])),
        parent["assets"]["stock"]["sha256"],
    )
    require_equal(
        "model manifest SHA-256",
        sha256_file(Path(parent["assets"]["model_manifest"]["path"])),
        parent["assets"]["model_manifest"]["sha256"],
    )

    target_payload = b"".join(selected_lines)
    output_targets = args.output_dir / "locked_targets.jsonl"
    write_frozen(output_targets, target_payload)
    id_payload = ("\n".join(selected_ids) + "\n").encode("utf-8")
    pilot_id_payload = ("\n".join(pilot_ids) + "\n").encode("utf-8")

    child = copy.deepcopy(parent)
    child["claim_policy"] = "LOCKED_CONFIRMATORY500_INPUTS_ONLY_NO_OUTCOMES_INSPECTED"
    child["selection"] = {
        "definition": (
            "Parent locked-target source-order positions 500 through 999 (zero-based, "
            "half-open interval [500, 1000))."
        ),
        "parent_locked_records": EXPECTED_PARENT_RECORDS,
        "previous_pilot_records_excluded": CONFIRMATORY_OFFSET,
        "confirmatory_records": CONFIRMATORY_RECORDS,
        "source_order_preserved": True,
        "selection_uses_only_preexisting_source_position": True,
        "confirmatory_outcomes_or_route_labels_inspected": False,
        "frozen_on": "2026-10-06",
    }
    child["parent_lock"] = {
        "path": str(args.parent_lock),
        "sha256": parent_lock_sha,
        "locked_targets_sha256": parent["assets"]["locked_targets"]["sha256"],
    }
    child["assets"]["locked_targets"] = {
        "path": str(output_targets),
        "sha256": hashlib.sha256(target_payload).hexdigest(),
        "records": CONFIRMATORY_RECORDS,
        "first_parent_position": CONFIRMATORY_OFFSET,
        "last_parent_position_inclusive": stop - 1,
        "target_id_sha256": hashlib.sha256(id_payload).hexdigest(),
    }
    child["confirmatory_protocol"] = {
        "schema": "dgta-paroutes-confirmatory500-selection-v1",
        "selection_script": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
        },
        "excluded_pilot500_target_id_sha256": hashlib.sha256(
            pilot_id_payload
        ).hexdigest(),
        "expected_shards": 2,
        "expected_records_per_shard": 250,
        "interpretation": (
            "This cohort is independent of the first Pilot-500 outcomes. The model, stock, "
            "search code, three-stage cascade, budgets, and seed remain frozen."
        ),
    }
    output_manifest = args.output_dir / "lock_manifest.json"
    write_frozen(output_manifest, canonical_json_bytes(child))
    print(json.dumps(child, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
