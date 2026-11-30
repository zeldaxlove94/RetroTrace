#!/usr/bin/env python3
"""Freeze, validate, and compare a post-hoc Locked-1000 branch ablation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any


MANIFEST_SCHEMA = "dgta-paroutes-locked1000-branch-ablation-manifest-v1"
FINAL_SCHEMA = "dgta-paroutes-locked1000-branch-ablation-summary-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
    return rows


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def require_equal(label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise RuntimeError(f"{label} mismatch: actual={actual!r}, expected={expected!r}")


def selection_key(salt: str, cohort: int, row: dict[str, Any]) -> str:
    payload = "|".join(
        (
            salt,
            str(cohort),
            str(row["target_id"]),
            str(row["product_smiles"]),
        )
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def wilson(successes: int, records: int) -> dict[str, float]:
    if records == 0:
        return {"low": 0.0, "high": 0.0}
    z = 1.959963984540054
    rate = successes / records
    denominator = 1.0 + z * z / records
    center = (rate + z * z / (2.0 * records)) / denominator
    half = (
        z
        * math.sqrt(
            rate * (1.0 - rate) / records
            + z * z / (4.0 * records * records)
        )
        / denominator
    )
    return {"low": center - half, "high": center + half}


def exact_mcnemar(first_only: int, second_only: int) -> float:
    discordant = first_only + second_only
    if discordant == 0:
        return 1.0
    tail = min(first_only, second_only)
    numerator = sum(math.comb(discordant, value) for value in range(tail + 1))
    return min(1.0, 2.0 * numerator / (2**discordant))


def validate_software(manifest: dict[str, Any], repo_root: Path) -> None:
    mismatches = {}
    for relative, record in manifest["software"]["code"].items():
        path = repo_root / relative
        actual = sha256_file(path) if path.is_file() else None
        if actual != record["sha256"]:
            mismatches[relative] = {"actual": actual, "locked": record["sha256"]}
    if mismatches:
        raise RuntimeError(f"Frozen code mismatch: {mismatches}")


def command_freeze(args: argparse.Namespace) -> None:
    if args.per_cohort <= 0 or args.per_cohort > 500:
        raise ValueError("--per-cohort must be in [1, 500]")
    for path in (
        args.cohort1_targets,
        args.cohort2_targets,
        args.stock,
        args.model_manifest,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    cohort1_all = read_jsonl(args.cohort1_targets)
    cohort2_all = read_jsonl(args.cohort2_targets)
    if len(cohort1_all) < args.cohort1_records:
        raise RuntimeError("Cohort-1 target source is too short")
    require_equal("cohort-2 records", len(cohort2_all), args.cohort2_records)
    cohort_rows = [
        cohort1_all[: args.cohort1_records],
        cohort2_all[: args.cohort2_records],
    ]
    all_ids = []
    for cohort_index, rows in enumerate(cohort_rows, 1):
        ids = [str(row["target_id"]) for row in rows]
        require_equal(f"cohort-{cohort_index} unique IDs", len(set(ids)), len(ids))
        all_ids.append(set(ids))
    if all_ids[0] & all_ids[1]:
        raise RuntimeError("The two evaluated cohorts overlap")

    selected = []
    selection_reports = []
    for cohort_index, rows in enumerate(cohort_rows, 1):
        ranked = sorted(
            rows,
            key=lambda row: (
                selection_key(args.salt, cohort_index, row),
                str(row["target_id"]),
            ),
        )
        chosen = ranked[: args.per_cohort]
        selection_reports.append(
            {
                "cohort_index": cohort_index,
                "source_records": len(rows),
                "selected_records": len(chosen),
                "selected_target_ids": [str(row["target_id"]) for row in chosen],
            }
        )
        for row in chosen:
            selected.append({**row, "ablation_cohort_index": cohort_index})
    selected.sort(
        key=lambda row: (
            int(row["ablation_cohort_index"]),
            int(row.get("source_index", 0)),
            str(row["target_id"]),
        )
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected_path = args.output_dir / "targets.jsonl"
    atomic_jsonl(selected_path, selected)

    repo_root = args.repo_root.resolve()
    code_relpaths = [
        "experiments/weighted_astar_v1/single_step_expander.py",
        "experiments/weighted_astar_v1/weighted_astar.py",
        "experiments/weighted_astar_v1/run_weighted_astar_pilot.py",
        "experiments/weighted_astar_v1/locked1000_branch_ablation_protocol.py",
    ]
    code = {}
    for relative in code_relpaths:
        path = repo_root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        code[relative] = {"path": str(path), "sha256": sha256_file(path)}

    model = load_json(args.model_manifest)
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "claim_policy": "POST_HOC_COMPONENT_ABLATION_ON_COMPLETED_LOCKED_TARGETS",
        "selection": {
            "method": (
                "The lowest SHA-256 ranks of salt, cohort index, target ID, and "
                "product SMILES; 100 targets per completed cohort by default."
            ),
            "salt": args.salt,
            "outcomes_used_for_selection": False,
            "selected_after_primary_outcomes_existed": True,
            "intended_use": "component ablation only; no parameter tuning",
            "cohorts": selection_reports,
            "records": len(selected),
        },
        "assets": {
            "cohort1_targets": {
                "path": str(args.cohort1_targets),
                "sha256": sha256_file(args.cohort1_targets),
                "evaluated_prefix_records": args.cohort1_records,
            },
            "cohort2_targets": {
                "path": str(args.cohort2_targets),
                "sha256": sha256_file(args.cohort2_targets),
                "evaluated_records": args.cohort2_records,
            },
            "selected_targets": {
                "path": str(selected_path),
                "sha256": sha256_file(selected_path),
                "records": len(selected),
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
            "algorithm": "AND-state Weighted A*",
            "weight": 1.5,
            "heuristic": "complexity",
            "step_penalty": 0.0,
            "probability_mode": "global_softmax",
            "branch_modes": ["product", "edit"],
            "dual_reference": "reuse frozen Stage-1 outcomes on the same targets",
            "max_expansion_requests": 100,
            "max_depth": None,
            "time_limit_seconds": 300.0,
            "candidates_per_branch": 5,
            "num_beams": 5,
            "seed": 42,
        },
        "interpretation": {
            "product_only": (
                "Removes the reaction-center-conditioned Edit generator. The frozen "
                "reranker still receives DGTA confidence features, so this is an Edit-"
                "branch ablation rather than removal of every DGTA-derived feature."
            ),
            "edit_only": "Uses only the DGTA reaction-center-conditioned generator.",
            "dual": "Uses the union of Product and Edit candidates with the reranker.",
        },
    }
    manifest_path = args.output_dir / "manifest.json"
    atomic_json(manifest_path, manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


def command_finalize(args: argparse.Namespace) -> None:
    manifest = load_json(args.manifest)
    require_equal("manifest schema", manifest.get("schema"), MANIFEST_SCHEMA)
    if args.branch_mode not in manifest["frozen_search"]["branch_modes"]:
        raise RuntimeError(f"Unsupported frozen branch mode: {args.branch_mode}")
    repo_root = args.repo_root.resolve()
    validate_software(manifest, repo_root)

    assets = manifest["assets"]
    checks = {
        "selected targets": (sha256_file(args.targets), assets["selected_targets"]["sha256"]),
        "stock": (sha256_file(args.stock), assets["stock"]["sha256"]),
        "model manifest": (sha256_file(args.model_manifest), assets["model_manifest"]["sha256"]),
    }
    mismatches = {
        name: {"actual": actual, "locked": expected}
        for name, (actual, expected) in checks.items()
        if actual != expected
    }
    if mismatches:
        raise RuntimeError(f"Frozen asset mismatch: {mismatches}")

    raw = load_json(args.raw_summary)
    require_equal("raw schema", raw.get("schema"), "dgta-weighted-astar-pilot-summary-v1")
    selected = read_jsonl(args.targets)
    selected_ids = [str(row["target_id"]) for row in selected]
    raw_ids = [str(row["target_id"]) for row in raw["targets"]]
    require_equal("completed target IDs", raw_ids, selected_ids)
    require_equal("completed records", raw["counts"]["completed"], len(selected_ids))

    config = raw["run_config"]
    frozen = manifest["frozen_search"]
    expected = {
        "weight": frozen["weight"],
        "heuristic": frozen["heuristic"],
        "step_penalty": frozen["step_penalty"],
        "branch_mode": args.branch_mode,
        "probability_mode": frozen["probability_mode"],
        "max_expansion_requests": frozen["max_expansion_requests"],
        "max_depth": frozen["max_depth"],
        "time_limit_seconds": frozen["time_limit_seconds"],
        "seed": frozen["seed"],
        "max_targets": len(selected_ids),
        "targets_sha256": assets["selected_targets"]["sha256"],
        "stock_sha256": assets["stock"]["sha256"],
        "manifest_fingerprint": assets["model_manifest"]["fingerprint"],
    }
    config_mismatches = {
        key: {"actual": config.get(key), "locked": value}
        for key, value in expected.items()
        if config.get(key) != value
    }
    if config_mismatches:
        raise RuntimeError(f"Frozen run configuration mismatch: {config_mismatches}")
    require_equal("selected target order", config["selected_target_ids"], selected_ids)

    result = {
        "schema": FINAL_SCHEMA,
        "claim_policy": manifest["claim_policy"],
        "branch_mode": args.branch_mode,
        "manifest": {"path": str(args.manifest), "sha256": sha256_file(args.manifest)},
        "raw_summary": {
            "path": str(args.raw_summary),
            "sha256": sha256_file(args.raw_summary),
            "historical_claim_policy": raw["claim_policy"],
        },
        "run_config": config,
        "counts": raw["counts"],
        "rates": raw["rates"],
        "means": raw["means"],
        "totals": raw["totals"],
        "terminations": raw["terminations"],
        "targets": raw["targets"],
    }
    atomic_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


def mode_summary(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    successes = sum(bool(row[mode]["success"]) for row in rows)
    requests = sum(int(row[mode]["expansion_requests"]) for row in rows)
    records = len(rows)
    return {
        "records": records,
        "successes": successes,
        "success_rate": successes / records if records else 0.0,
        "wilson_95": wilson(successes, records),
        "expansion_requests": requests,
        "mean_expansion_requests": requests / records if records else 0.0,
    }


def pairwise(rows: list[dict[str, Any]], first: str, second: str) -> dict[str, Any]:
    both = sum(row[first]["success"] and row[second]["success"] for row in rows)
    first_only = sum(row[first]["success"] and not row[second]["success"] for row in rows)
    second_only = sum(row[second]["success"] and not row[first]["success"] for row in rows)
    neither = len(rows) - both - first_only - second_only
    return {
        "first": first,
        "second": second,
        "counts": {
            "both_success": both,
            "first_only": first_only,
            "second_only": second_only,
            "neither_success": neither,
        },
        "absolute_success_rate_difference_first_minus_second": (
            (first_only - second_only) / len(rows) if rows else 0.0
        ),
        "paired_exact_mcnemar_p": exact_mcnemar(first_only, second_only),
    }


def command_compare(args: argparse.Namespace) -> None:
    manifest = load_json(args.manifest)
    require_equal("manifest schema", manifest.get("schema"), MANIFEST_SCHEMA)
    validate_software(manifest, args.repo_root.resolve())
    targets = read_jsonl(Path(manifest["assets"]["selected_targets"]["path"]))
    selected_ids = [str(row["target_id"]) for row in targets]
    selected_set = set(selected_ids)

    branch_documents = {}
    for path, expected_mode in ((args.product_summary, "product"), (args.edit_summary, "edit")):
        document = load_json(path)
        require_equal("branch summary schema", document.get("schema"), FINAL_SCHEMA)
        require_equal("branch mode", document.get("branch_mode"), expected_mode)
        require_equal("branch manifest SHA", document["manifest"]["sha256"], sha256_file(args.manifest))
        require_equal(
            "branch target IDs",
            [str(row["target_id"]) for row in document["targets"]],
            selected_ids,
        )
        branch_documents[expected_mode] = document

    dual_index: dict[str, dict[str, Any]] = {}
    dual_hashes = []
    for path in args.dual_summary:
        document = load_json(path)
        require_equal("dual summary schema", document.get("schema"), "dgta-weighted-astar-pilot-summary-v1")
        config = document["run_config"]
        require_equal("dual branch mode", config["branch_mode"], "dual")
        require_equal("dual probability mode", config["probability_mode"], "global_softmax")
        require_equal("dual request limit", config["max_expansion_requests"], 100)
        require_equal(
            "dual model fingerprint",
            config["manifest_fingerprint"],
            manifest["assets"]["model_manifest"]["fingerprint"],
        )
        dual_hashes.append({"path": str(path), "sha256": sha256_file(path)})
        for row in document["targets"]:
            target_id = str(row["target_id"])
            if target_id not in selected_set:
                continue
            if target_id in dual_index:
                raise RuntimeError(f"Duplicate selected dual target: {target_id}")
            dual_index[target_id] = row
    missing = sorted(selected_set - set(dual_index))
    if missing:
        raise RuntimeError(f"Selected targets absent from dual summaries: {missing[:10]}")

    product_index = {str(row["target_id"]): row for row in branch_documents["product"]["targets"]}
    edit_index = {str(row["target_id"]): row for row in branch_documents["edit"]["targets"]}
    rows = []
    for target in targets:
        target_id = str(target["target_id"])
        rows.append(
            {
                "target_id": target_id,
                "cohort_index": int(target["ablation_cohort_index"]),
                "dual": {
                    "success": bool(dual_index[target_id]["stock_connected"]),
                    "expansion_requests": int(dual_index[target_id]["expansion_requests"]),
                },
                "product": {
                    "success": bool(product_index[target_id]["stock_connected"]),
                    "expansion_requests": int(product_index[target_id]["expansion_requests"]),
                },
                "edit": {
                    "success": bool(edit_index[target_id]["stock_connected"]),
                    "expansion_requests": int(edit_index[target_id]["expansion_requests"]),
                },
            }
        )

    result = {
        "schema": "dgta-paroutes-locked1000-branch-ablation-comparison-v1",
        "claim_policy": manifest["claim_policy"],
        "records": len(rows),
        "manifest": {"path": str(args.manifest), "sha256": sha256_file(args.manifest)},
        "source_hashes": {
            "product": sha256_file(args.product_summary),
            "edit": sha256_file(args.edit_summary),
            "dual": dual_hashes,
        },
        "modes": {mode: mode_summary(rows, mode) for mode in ("dual", "product", "edit")},
        "pairwise": {
            "dual_vs_product": pairwise(rows, "dual", "product"),
            "dual_vs_edit": pairwise(rows, "dual", "edit"),
            "edit_vs_product": pairwise(rows, "edit", "product"),
        },
        "targets": rows,
        "interpretation": manifest["interpretation"],
    }
    atomic_json(args.output, result)
    print(json.dumps({key: result[key] for key in ("schema", "records", "modes", "pairwise", "interpretation")}, indent=2, ensure_ascii=False), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--cohort1-targets", type=Path, required=True)
    freeze.add_argument("--cohort1-records", type=int, default=500)
    freeze.add_argument("--cohort2-targets", type=Path, required=True)
    freeze.add_argument("--cohort2-records", type=int, default=500)
    freeze.add_argument("--stock", type=Path, required=True)
    freeze.add_argument("--model-manifest", type=Path, required=True)
    freeze.add_argument("--repo-root", type=Path, required=True)
    freeze.add_argument("--output-dir", type=Path, required=True)
    freeze.add_argument("--per-cohort", type=int, default=100)
    freeze.add_argument("--salt", default="dgta-paroutes-n5-branch-ablation-v1")
    freeze.set_defaults(func=command_freeze)

    finalize = subparsers.add_parser("finalize")
    finalize.add_argument("--manifest", type=Path, required=True)
    finalize.add_argument("--targets", type=Path, required=True)
    finalize.add_argument("--stock", type=Path, required=True)
    finalize.add_argument("--model-manifest", type=Path, required=True)
    finalize.add_argument("--raw-summary", type=Path, required=True)
    finalize.add_argument("--branch-mode", choices=("product", "edit"), required=True)
    finalize.add_argument("--repo-root", type=Path, required=True)
    finalize.add_argument("--output", type=Path, required=True)
    finalize.set_defaults(func=command_finalize)

    compare = subparsers.add_parser("compare")
    compare.add_argument("--manifest", type=Path, required=True)
    compare.add_argument("--product-summary", type=Path, required=True)
    compare.add_argument("--edit-summary", type=Path, required=True)
    compare.add_argument("--dual-summary", type=Path, action="append", required=True)
    compare.add_argument("--repo-root", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    compare.set_defaults(func=command_compare)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
