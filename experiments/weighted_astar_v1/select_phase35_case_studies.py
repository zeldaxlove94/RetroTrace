#!/usr/bin/env python3
"""Deterministically select audited Phase-35 retrosynthesis case studies."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable


SCHEMA = "dgta-phase35-case-selection-v1"
SALT = "dgta-bio-case-study-v1"

EXPECTED_HASHES = {
    "paroutes_stage1_summary": "7b4972a20cace2b7195ed5d660401f536567b49933123dd131f4671b6de96b05",
    "paroutes_stage1_per_target": "faa402cc62107b2ac65bb2c6d34d219db813e1aea1df58295f51e09b1416d0de",
    "paroutes_phase33_summary": "6af9b150516a1158afbcae6e4583c62b20343c651c938269787f1a452a165e34",
    "paroutes_phase33_per_target": "86de27f80e13da20457cb933f5acf9a134da13dd0a03c7abddeef8f520d607ca",
    "chembl_summary": "717a3abf845bd2b959138000a0e3fb428b34dce00cf1d7b71414b41560c71042",
    "chembl_per_target": "a42213c8863f1430cb672adb40d7bb18cb52921964e5fef2eb4c0c0e305ac412",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_hash(label: str, path: Path) -> dict[str, Any]:
    actual = sha256_file(path)
    expected = EXPECTED_HASHES[label]
    if actual != expected:
        raise RuntimeError(
            f"Authoritative hash mismatch for {label}: actual={actual}, expected={expected}, path={path}"
        )
    return {"path": str(path), "sha256": actual}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise RuntimeError(f"Non-object JSONL record at {path}:{line_number}")
            rows.append(value)
    return rows


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def quantile(values: Iterable[int | float], q: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("Cannot compute a quantile of an empty collection")
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def raw_target_path(root: Path, shard: int, target_id: str, shards: int = 4) -> Path:
    return root / f"shard_{shard}_of_{shards}" / "raw_runner" / "targets" / f"{target_id}.json"


def load_detail(path: Path, expected_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    record = read_json(path)
    actual_id = str(record.get("target", {}).get("target_id"))
    if actual_id != expected_id:
        raise RuntimeError(f"Target identity mismatch at {path}: {actual_id} != {expected_id}")
    result = record.get("result")
    if not isinstance(result, dict):
        raise RuntimeError(f"Missing result object at {path}")
    route = result.get("route")
    if not isinstance(route, list):
        raise RuntimeError(f"Missing route list at {path}")
    return record, result


def source_profile(route: list[dict[str, Any]]) -> dict[str, Any]:
    edit_only = 0
    product_only = 0
    cross_branch = 0
    neither = 0
    for action in route:
        sources = set(str(value) for value in action.get("sources", []))
        if sources == {"edit"}:
            edit_only += 1
        elif sources == {"product"}:
            product_only += 1
        elif {"edit", "product"}.issubset(sources):
            cross_branch += 1
        else:
            neither += 1
    mixed = (edit_only > 0 and product_only > 0) or (
        cross_branch > 0 and (edit_only > 0 or product_only > 0)
    )
    return {
        "edit_only_actions": edit_only,
        "product_only_actions": product_only,
        "cross_branch_actions": cross_branch,
        "unclassified_actions": neither,
        "mixed_source_eligible": mixed,
    }


def selection_digest(panel: str, target_id: str) -> str:
    return hashlib.sha256(f"{SALT}|{panel}|{target_id}".encode("utf-8")).hexdigest()


def normalize_route(result: dict[str, Any]) -> list[dict[str, Any]]:
    normalized = []
    for index, action in enumerate(result.get("route", []), 1):
        normalized.append(
            {
                "step": index,
                "product": str(action.get("product", "")),
                "product_depth": action.get("product_depth"),
                "precursors": [str(value) for value in action.get("precursors", [])],
                "precursors_in_stock": [
                    str(value) for value in action.get("precursors_in_stock", [])
                ],
                "sources": [str(value) for value in action.get("sources", [])],
                "candidate_rank": action.get("candidate_rank"),
                "policy_probability": action.get("policy_probability"),
                "policy_probability_mode": action.get("policy_probability_mode"),
                "policy_probability_components": action.get(
                    "policy_probability_components", {}
                ),
                "action_cost": action.get("action_cost"),
            }
        )
    return normalized


def candidate_metadata(
    panel: str,
    row: dict[str, Any],
    raw_path: Path,
    result: dict[str, Any],
    profile: dict[str, Any],
) -> dict[str, Any]:
    target_id = str(row["target_id"])
    metrics = result.get("metrics", {})
    return {
        "target_id": target_id,
        "selection_digest": selection_digest(panel, target_id),
        "raw_result_path": str(raw_path),
        "raw_result_sha256": sha256_file(raw_path),
        "success": bool(result.get("success")),
        "termination": str(result.get("termination")),
        "route_reactions": int(result.get("route_reactions", len(result.get("route", [])))),
        "logical_requests": int(row["logical_requests"]),
        "elapsed_seconds": float(row["elapsed_seconds"]),
        "remaining_unsolved_count": len(result.get("remaining_unsolved", [])),
        "source_profile": profile,
        "runner_metrics": {
            "expanded_states": metrics.get("expanded_states"),
            "generated_states": metrics.get("generated_states"),
            "dead_ends": metrics.get("dead_ends"),
            "rejected_cycles": metrics.get("rejected_cycles"),
            "rejected_depth": metrics.get("rejected_depth"),
        },
    }


def choose(candidates: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not candidates:
        raise RuntimeError("No case-study candidate satisfies the frozen eligibility rules")
    ranked = sorted(candidates, key=lambda row: (row["selection_digest"], row["target_id"]))
    return ranked[0], ranked[:5]


def verify_stock_leaves_text(path: Path, leaves: set[str]) -> dict[str, Any]:
    remaining = set(leaves)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            value = line.strip()
            if value in remaining:
                remaining.remove(value)
                if not remaining:
                    break
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "requested_leaves": len(leaves),
        "verified_leaves": len(leaves) - len(remaining),
        "missing": sorted(remaining),
    }


def verify_stock_leaves_csv(path: Path, leaves: set[str], column: str = "mol") -> dict[str, Any]:
    remaining = set(leaves)
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or column not in reader.fieldnames:
            raise RuntimeError(f"Stock CSV lacks required column {column!r}: {path}")
        for row in reader:
            value = str(row.get(column, "")).strip()
            if value in remaining:
                remaining.remove(value)
                if not remaining:
                    break
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "column": column,
        "requested_leaves": len(leaves),
        "verified_leaves": len(leaves) - len(remaining),
        "missing": sorted(remaining),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paroutes-stage1-summary", type=Path, required=True)
    parser.add_argument("--paroutes-stage1-per-target", type=Path, required=True)
    parser.add_argument("--paroutes-stage1-dir", type=Path, required=True)
    parser.add_argument("--paroutes-phase33-summary", type=Path, required=True)
    parser.add_argument("--paroutes-phase33-per-target", type=Path, required=True)
    parser.add_argument("--chembl-summary", type=Path, required=True)
    parser.add_argument("--chembl-per-target", type=Path, required=True)
    parser.add_argument("--chembl-stage1-dir", type=Path, required=True)
    parser.add_argument("--paroutes-stock", type=Path)
    parser.add_argument("--chembl-stock-csv", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    sources = {
        "paroutes_stage1_summary": require_hash(
            "paroutes_stage1_summary", args.paroutes_stage1_summary
        ),
        "paroutes_stage1_per_target": require_hash(
            "paroutes_stage1_per_target", args.paroutes_stage1_per_target
        ),
        "paroutes_phase33_summary": require_hash(
            "paroutes_phase33_summary", args.paroutes_phase33_summary
        ),
        "paroutes_phase33_per_target": require_hash(
            "paroutes_phase33_per_target", args.paroutes_phase33_per_target
        ),
        "chembl_summary": require_hash("chembl_summary", args.chembl_summary),
        "chembl_per_target": require_hash("chembl_per_target", args.chembl_per_target),
    }

    paroutes_rows = read_jsonl(args.paroutes_stage1_per_target)
    phase33_rows = read_jsonl(args.paroutes_phase33_per_target)
    chembl_rows = read_jsonl(args.chembl_per_target)
    if len(paroutes_rows) != 10_000 or len(phase33_rows) != 10_000:
        raise RuntimeError("PaRoutes Stage-1 and Phase-33 files must each contain 10,000 records")
    if len(chembl_rows) != 1_000:
        raise RuntimeError("ChEMBL full result must contain 1,000 records")
    if len({row["target_id"] for row in paroutes_rows}) != len(paroutes_rows):
        raise RuntimeError("Duplicate PaRoutes target IDs")
    if len({row["target_id"] for row in chembl_rows}) != len(chembl_rows):
        raise RuntimeError("Duplicate ChEMBL target IDs")

    phase33_by_id = {str(row["target_id"]): row for row in phase33_rows}
    if set(phase33_by_id) != {str(row["target_id"]) for row in paroutes_rows}:
        raise RuntimeError("Stage-1 and Phase-33 PaRoutes target coverage differs")

    paroutes_success_requests = [
        int(row["logical_requests"]) for row in paroutes_rows if bool(row["success"])
    ]
    chembl_success_requests = [
        int(row["logical_requests"]) for row in chembl_rows if bool(row["success"])
    ]
    paroutes_iqr = [
        quantile(paroutes_success_requests, 0.25),
        quantile(paroutes_success_requests, 0.75),
    ]
    chembl_iqr = [
        quantile(chembl_success_requests, 0.25),
        quantile(chembl_success_requests, 0.75),
    ]

    panel_a = []
    panel_c_time = []
    panel_c_expansion = []
    detail_cache: dict[tuple[str, str], tuple[Path, dict[str, Any], dict[str, Any]]] = {}
    for row in paroutes_rows:
        target_id = str(row["target_id"])
        path = raw_target_path(args.paroutes_stage1_dir, int(row["shard"]), target_id)
        record, result = load_detail(path, target_id)
        detail_cache[("paroutes", target_id)] = (path, record, result)
        profile = source_profile(result["route"])
        requests = int(row["logical_requests"])
        route_length = int(result.get("route_reactions", len(result["route"])))
        if (
            bool(row["success"])
            and 3 <= route_length <= 5
            and paroutes_iqr[0] <= requests <= paroutes_iqr[1]
            and profile["mixed_source_eligible"]
        ):
            panel_a.append(candidate_metadata("A", row, path, result, profile))

        final = phase33_by_id[target_id]
        if (
            not bool(final["success"])
            and str(row["termination"]) in {"time_limit", "expansion_limit"}
            and len(result["route"]) >= 1
            and len(result.get("remaining_unsolved", [])) >= 1
        ):
            candidate = candidate_metadata("C", row, path, result, profile)
            candidate["final_phase33_success"] = False
            candidate["stage_requests"] = final.get("stage_requests")
            if str(row["termination"]) == "time_limit":
                panel_c_time.append(candidate)
            else:
                panel_c_expansion.append(candidate)

    panel_b_base = []
    panel_b_mixed = []
    for row in chembl_rows:
        target_id = str(row["target_id"])
        path = raw_target_path(args.chembl_stage1_dir, int(row["shard"]), target_id)
        record, result = load_detail(path, target_id)
        detail_cache[("chembl", target_id)] = (path, record, result)
        profile = source_profile(result["route"])
        requests = int(row["logical_requests"])
        route_length = int(result.get("route_reactions", len(result["route"])))
        if (
            bool(row["success"])
            and not bool(row["training_product_overlap"])
            and 3 <= route_length <= 5
            and chembl_iqr[0] <= requests <= chembl_iqr[1]
        ):
            candidate = candidate_metadata("B", row, path, result, profile)
            candidate["training_product_overlap"] = False
            panel_b_base.append(candidate)
            if profile["mixed_source_eligible"]:
                panel_b_mixed.append(candidate)

    selected_a, top_a = choose(panel_a)
    panel_b_pool = panel_b_mixed if panel_b_mixed else panel_b_base
    selected_b, top_b = choose(panel_b_pool)
    panel_c_pool = panel_c_time if panel_c_time else panel_c_expansion
    selected_c, top_c = choose(panel_c_pool)

    panels = {
        "A": {
            "role": "PaRoutes Stage-1 mixed-branch success",
            "eligibility_count": len(panel_a),
            "selection_relaxation": None,
            "selected": selected_a,
            "top_five": top_a,
        },
        "B": {
            "role": "ChEMBL training-non-overlap success",
            "eligibility_count_before_source_preference": len(panel_b_base),
            "eligibility_count": len(panel_b_pool),
            "selection_relaxation": (
                None if panel_b_mixed else "No mixed-source candidate; source condition relaxed"
            ),
            "selected": selected_b,
            "top_five": top_b,
        },
        "C": {
            "role": "final PaRoutes failure boundary",
            "time_limit_eligibility_count": len(panel_c_time),
            "expansion_limit_eligibility_count": len(panel_c_expansion),
            "eligibility_count": len(panel_c_pool),
            "selection_relaxation": (
                None if panel_c_time else "No eligible time-limit case; used expansion-limit stratum"
            ),
            "selected": selected_c,
            "top_five": top_c,
        },
    }

    route_payload = {"schema": "dgta-phase35-case-routes-v1", "panels": {}}
    panel_benchmark = {"A": "paroutes", "B": "chembl", "C": "paroutes"}
    for panel, panel_data in panels.items():
        target_id = panel_data["selected"]["target_id"]
        _, record, result = detail_cache[(panel_benchmark[panel], target_id)]
        route_payload["panels"][panel] = {
            "target_id": target_id,
            "target_smiles": str(record["target"]["product_smiles"]),
            "success": bool(result["success"]),
            "termination": str(result["termination"]),
            "route_reactions": int(result.get("route_reactions", len(result["route"]))),
            "route_cost": result.get("route_cost"),
            "remaining_unsolved": [str(value) for value in result.get("remaining_unsolved", [])],
            "route": normalize_route(result),
        }

    stock_a_c = {
        value
        for panel in ("A", "C")
        for action in route_payload["panels"][panel]["route"]
        for value in action["precursors_in_stock"]
    }
    stock_b = {
        value
        for action in route_payload["panels"]["B"]["route"]
        for value in action["precursors_in_stock"]
    }
    stock_audit: dict[str, Any] = {"status": "not_requested"}
    if args.paroutes_stock or args.chembl_stock_csv:
        if not args.paroutes_stock or not args.chembl_stock_csv:
            raise RuntimeError("Provide both --paroutes-stock and --chembl-stock-csv")
        stock_audit = {
            "status": "complete",
            "paroutes": verify_stock_leaves_text(args.paroutes_stock, stock_a_c),
            "chembl": verify_stock_leaves_csv(args.chembl_stock_csv, stock_b),
        }
        missing = stock_audit["paroutes"]["missing"] + stock_audit["chembl"]["missing"]
        if missing:
            raise RuntimeError(f"Displayed stock leaves failed membership verification: {missing}")

    selection = {
        "schema": SCHEMA,
        "purpose": "Freeze representative and boundary cases without visual cherry-picking.",
        "selection_salt": SALT,
        "sources": sources,
        "request_iqr": {"paroutes_success": paroutes_iqr, "chembl_success": chembl_iqr},
        "panels": panels,
        "stock_membership_audit": stock_audit,
        "claim_boundary": (
            "Illustrative model-generated routes are not evidence of experimental feasibility; "
            "an unsuccessful bounded search is not evidence that a target is unsynthesizable."
        ),
    }

    selection_path = args.output_dir / "case_selection.json"
    routes_path = args.output_dir / "case_routes.json"
    atomic_text(selection_path, json.dumps(selection, indent=2, ensure_ascii=False) + "\n")
    atomic_text(routes_path, json.dumps(route_payload, indent=2, ensure_ascii=False) + "\n")

    audit_lines = [
        "# Phase 35 case-study selection audit",
        "",
        f"- Schema: `{SCHEMA}`",
        f"- Selection salt: `{SALT}`",
        f"- Stock audit: `{stock_audit['status']}`",
        "",
        "| Panel | Selected target | Role | Eligible | Relaxation |",
        "|---|---|---|---:|---|",
    ]
    for panel, value in panels.items():
        audit_lines.append(
            f"| {panel} | `{value['selected']['target_id']}` | {value['role']} | "
            f"{value['eligibility_count']} | {value['selection_relaxation'] or 'None'} |"
        )
    audit_lines.extend(
        [
            "",
            "All examples were chosen by eligibility filtering followed by fixed-salt SHA-256 ordering.",
            "No rendered molecule or route was inspected before selection.",
            "Model-generated stock-connected routes are not experimentally validated.",
        ]
    )
    audit_path = args.output_dir / "case_study_audit.md"
    atomic_text(audit_path, "\n".join(audit_lines) + "\n")

    receipt = {
        "case_selection": {"path": str(selection_path), "sha256": sha256_file(selection_path)},
        "case_routes": {"path": str(routes_path), "sha256": sha256_file(routes_path)},
        "audit": {"path": str(audit_path), "sha256": sha256_file(audit_path)},
        "selected_target_ids": {
            panel: panels[panel]["selected"]["target_id"] for panel in ("A", "B", "C")
        },
    }
    print(json.dumps(receipt, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
