#!/usr/bin/env python3
"""Disjoint confirmatory matched-candidate control for the Locked-1000 study."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any


MANIFEST_SCHEMA = "dgta-paroutes-candidate-budget-confirm-manifest-v1"
SUMMARY_SCHEMA = "dgta-paroutes-candidate-budget-confirm-summary-v1"
COMPARISON_SCHEMA = "dgta-paroutes-candidate-budget-confirm-comparison-v1"
PHASE14_MANIFEST_SCHEMA = "dgta-paroutes-locked1000-branch-ablation-manifest-v1"
PHASE15_COMPARISON_SCHEMA = "dgta-paroutes-locked1000-candidate-budget-comparison-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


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


def require_equal(label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise RuntimeError(f"{label} mismatch: actual={actual!r}, expected={expected!r}")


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


def mode_summary(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    records = len(rows)
    successes = sum(bool(row[mode]["success"]) for row in rows)
    requests = sum(int(row[mode]["expansion_requests"]) for row in rows)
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


def generation_config(mode: str) -> dict[str, Any]:
    return {
        "atom_threshold": 0.85,
        "candidates_per_branch": 10,
        "num_beams": 10,
        "max_input_length": 1024,
        "max_new_tokens": 256,
        "decoding": "deterministic_beam_search",
        "branch_mode": mode,
        "probability_mode": "global_softmax",
        "branch_prior": {"global": 1.0},
        "probability_interpretation": "globally_normalized_probability",
    }


def cache_namespace(model_fingerprint: str, mode: str) -> str:
    return stable_hash(
        {
            "manifest_fingerprint": model_fingerprint,
            "generation": generation_config(mode),
        }
    )


def selection_key(salt: str, cohort: int, row: dict[str, Any]) -> str:
    payload = "|".join(
        (salt, str(cohort), str(row["target_id"]), str(row["product_smiles"]))
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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
    phase14 = load_json(args.phase14_manifest)
    require_equal("Phase-14 manifest schema", phase14.get("schema"), PHASE14_MANIFEST_SCHEMA)
    phase15 = load_json(args.phase15_comparison)
    require_equal("Phase-15 comparison schema", phase15.get("schema"), PHASE15_COMPARISON_SCHEMA)
    require_equal("Phase-15 records", phase15.get("records"), 200)
    require_equal(
        "Phase-15 target set",
        {str(row["target_id"]) for row in phase15["targets"]},
        {str(value) for report in phase14["selection"]["cohorts"] for value in report["selected_target_ids"]},
    )
    excluded = {str(row["target_id"]) for row in phase15["targets"]}

    cohort1_all = read_jsonl(args.cohort1_targets)
    cohort2_all = read_jsonl(args.cohort2_targets)
    if len(cohort1_all) < args.cohort1_records:
        raise RuntimeError("Cohort-1 source is too short")
    require_equal("cohort-2 records", len(cohort2_all), args.cohort2_records)
    cohorts = [cohort1_all[: args.cohort1_records], cohort2_all]
    cohort_sets = [{str(row["target_id"]) for row in rows} for rows in cohorts]
    if cohort_sets[0] & cohort_sets[1]:
        raise RuntimeError("The two parent cohorts overlap")
    if not excluded <= (cohort_sets[0] | cohort_sets[1]):
        raise RuntimeError("Phase-15 targets are not contained in the parent cohorts")

    selected = []
    reports = []
    for cohort_index, rows in enumerate(cohorts, 1):
        available = [row for row in rows if str(row["target_id"]) not in excluded]
        ranked = sorted(
            available,
            key=lambda row: (
                selection_key(args.salt, cohort_index, row),
                str(row["target_id"]),
            ),
        )
        chosen = ranked[: args.per_cohort]
        require_equal(f"cohort-{cohort_index} selected records", len(chosen), args.per_cohort)
        reports.append(
            {
                "cohort_index": cohort_index,
                "parent_records": len(rows),
                "phase15_excluded": len(rows) - len(available),
                "available_records": len(available),
                "selected_records": len(chosen),
                "selected_target_ids": [str(row["target_id"]) for row in chosen],
            }
        )
        selected.extend({**row, "ablation_cohort_index": cohort_index} for row in chosen)
    selected.sort(
        key=lambda row: (
            int(row["ablation_cohort_index"]),
            int(row.get("source_index", 0)),
            str(row["target_id"]),
        )
    )
    require_equal("selected records", len(selected), 2 * args.per_cohort)
    if {str(row["target_id"]) for row in selected} & excluded:
        raise RuntimeError("Confirmatory selection overlaps Phase 15")

    for path in (args.stock, args.model_manifest):
        if not path.is_file():
            raise FileNotFoundError(path)
    model = load_json(args.model_manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    targets_path = args.output_dir / "targets.jsonl"
    atomic_jsonl(targets_path, selected)

    repo_root = args.repo_root.resolve()
    code_relpaths = [
        "experiments/weighted_astar_v1/single_step_expander.py",
        "experiments/weighted_astar_v1/weighted_astar.py",
        "experiments/weighted_astar_v1/run_weighted_astar_pilot.py",
        "experiments/weighted_astar_v1/locked1000_candidate_budget_confirm_protocol.py",
    ]
    code = {}
    for relative in code_relpaths:
        path = repo_root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        code[relative] = {"path": str(path), "sha256": sha256_file(path)}

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "claim_policy": "POST_HOC_DISJOINT_MATCHED_CANDIDATE_CONFIRMATION",
        "purpose": (
            "Confirm the candidate-matched Dual-5+5 versus Product-10/Edit-10 "
            "effect on a second outcome-independent, disjoint 200-target subset."
        ),
        "selection": {
            "method": "Lowest SHA-256 ranks after excluding all Phase-15 targets.",
            "salt": args.salt,
            "outcomes_used_for_selection": False,
            "specified_after_phase15_results": True,
            "cohorts": reports,
            "records": len(selected),
            "overlap_with_phase15": 0,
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
            "phase14_manifest": {
                "path": str(args.phase14_manifest),
                "sha256": sha256_file(args.phase14_manifest),
            },
            "phase15_comparison": {
                "path": str(args.phase15_comparison),
                "sha256": sha256_file(args.phase15_comparison),
            },
            "targets": {
                "path": str(targets_path),
                "sha256": sha256_file(targets_path),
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
            "candidates_per_branch": 10,
            "num_beams": 10,
            "expected_cache_namespaces": {
                mode: cache_namespace(model["fingerprint"], mode)
                for mode in ("product", "edit")
            },
            "dual_reference": "reuse frozen Dual-5+5 Stage-1 outcomes",
            "max_expansion_requests": 100,
            "max_depth": None,
            "time_limit_seconds": 300.0,
            "seed": 42,
        },
    }
    output = args.output_dir / "manifest.json"
    atomic_json(output, manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


def command_finalize(args: argparse.Namespace) -> None:
    manifest = load_json(args.manifest)
    require_equal("manifest schema", manifest.get("schema"), MANIFEST_SCHEMA)
    validate_software(manifest, args.repo_root.resolve())
    frozen = manifest["frozen_search"]
    if args.branch_mode not in frozen["branch_modes"]:
        raise RuntimeError(f"Unsupported branch mode: {args.branch_mode}")
    assets = manifest["assets"]
    checks = {
        "targets": (sha256_file(args.targets), assets["targets"]["sha256"]),
        "stock": (sha256_file(args.stock), assets["stock"]["sha256"]),
        "model manifest": (
            sha256_file(args.model_manifest),
            assets["model_manifest"]["sha256"],
        ),
    }
    mismatches = {
        name: {"actual": actual, "locked": expected}
        for name, (actual, expected) in checks.items()
        if actual != expected
    }
    if mismatches:
        raise RuntimeError(f"Frozen asset mismatch: {mismatches}")
    targets = read_jsonl(args.targets)
    target_ids = [str(row["target_id"]) for row in targets]
    raw = load_json(args.raw_summary)
    require_equal("raw schema", raw.get("schema"), "dgta-weighted-astar-pilot-summary-v1")
    require_equal("completed records", raw["counts"]["completed"], len(target_ids))
    require_equal("completed IDs", [str(row["target_id"]) for row in raw["targets"]], target_ids)
    config = raw["run_config"]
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
        "max_targets": len(target_ids),
        "targets_sha256": assets["targets"]["sha256"],
        "stock_sha256": assets["stock"]["sha256"],
        "manifest_fingerprint": assets["model_manifest"]["fingerprint"],
        "cache_namespace": frozen["expected_cache_namespaces"][args.branch_mode],
    }
    config_mismatches = {
        key: {"actual": config.get(key), "locked": value}
        for key, value in expected.items()
        if config.get(key) != value
    }
    if config_mismatches:
        raise RuntimeError(f"Frozen run configuration mismatch: {config_mismatches}")
    require_equal("selected target order", config["selected_target_ids"], target_ids)
    result = {
        "schema": SUMMARY_SCHEMA,
        "claim_policy": manifest["claim_policy"],
        "branch_mode": args.branch_mode,
        "candidate_count": 10,
        "num_beams": 10,
        "manifest": {"path": str(args.manifest), "sha256": sha256_file(args.manifest)},
        "raw_summary": {"path": str(args.raw_summary), "sha256": sha256_file(args.raw_summary)},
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


def command_compare(args: argparse.Namespace) -> None:
    manifest = load_json(args.manifest)
    require_equal("manifest schema", manifest.get("schema"), MANIFEST_SCHEMA)
    validate_software(manifest, args.repo_root.resolve())
    targets = read_jsonl(Path(manifest["assets"]["targets"]["path"]))
    target_ids = [str(row["target_id"]) for row in targets]
    target_set = set(target_ids)
    controls = {}
    for path, mode in ((args.product10_summary, "product"), (args.edit10_summary, "edit")):
        document = load_json(path)
        require_equal("control schema", document.get("schema"), SUMMARY_SCHEMA)
        require_equal("control branch", document["branch_mode"], mode)
        require_equal("control manifest", document["manifest"]["sha256"], sha256_file(args.manifest))
        require_equal("control IDs", [str(row["target_id"]) for row in document["targets"]], target_ids)
        controls[mode] = {str(row["target_id"]): row for row in document["targets"]}

    dual_index = {}
    dual_hashes = []
    for path in args.dual_summary:
        document = load_json(path)
        require_equal("dual schema", document.get("schema"), "dgta-weighted-astar-pilot-summary-v1")
        config = document["run_config"]
        require_equal("dual branch", config["branch_mode"], "dual")
        require_equal("dual probability", config["probability_mode"], "global_softmax")
        require_equal("dual request limit", config["max_expansion_requests"], 100)
        require_equal(
            "dual model fingerprint",
            config["manifest_fingerprint"],
            manifest["assets"]["model_manifest"]["fingerprint"],
        )
        dual_hashes.append({"path": str(path), "sha256": sha256_file(path)})
        for row in document["targets"]:
            target_id = str(row["target_id"])
            if target_id not in target_set:
                continue
            if target_id in dual_index:
                raise RuntimeError(f"Duplicate selected dual target: {target_id}")
            dual_index[target_id] = row
    require_equal("dual target set", set(dual_index), target_set)

    rows = []
    for target in targets:
        target_id = str(target["target_id"])
        rows.append(
            {
                "target_id": target_id,
                "cohort_index": int(target["ablation_cohort_index"]),
                "dual_5plus5": {
                    "success": bool(dual_index[target_id]["stock_connected"]),
                    "expansion_requests": int(dual_index[target_id]["expansion_requests"]),
                },
                "product_10": {
                    "success": bool(controls["product"][target_id]["stock_connected"]),
                    "expansion_requests": int(controls["product"][target_id]["expansion_requests"]),
                },
                "edit_10": {
                    "success": bool(controls["edit"][target_id]["stock_connected"]),
                    "expansion_requests": int(controls["edit"][target_id]["expansion_requests"]),
                },
            }
        )
    modes = ("dual_5plus5", "product_10", "edit_10")
    result = {
        "schema": COMPARISON_SCHEMA,
        "claim_policy": manifest["claim_policy"],
        "records": len(rows),
        "manifest": {"path": str(args.manifest), "sha256": sha256_file(args.manifest)},
        "source_hashes": {
            "product_10": sha256_file(args.product10_summary),
            "edit_10": sha256_file(args.edit10_summary),
            "dual": dual_hashes,
        },
        "modes": {mode: mode_summary(rows, mode) for mode in modes},
        "pairwise": {
            "dual_vs_product10": pairwise(rows, "dual_5plus5", "product_10"),
            "dual_vs_edit10": pairwise(rows, "dual_5plus5", "edit_10"),
            "product10_vs_edit10": pairwise(rows, "product_10", "edit_10"),
        },
        "targets": rows,
    }
    atomic_json(args.output, result)
    print(json.dumps({key: result[key] for key in ("schema", "records", "modes", "pairwise")}, indent=2, ensure_ascii=False), flush=True)


def command_combine(args: argparse.Namespace) -> None:
    first = load_json(args.phase15_comparison)
    second = load_json(args.confirm_comparison)
    require_equal("Phase-15 schema", first.get("schema"), PHASE15_COMPARISON_SCHEMA)
    require_equal("confirmatory schema", second.get("schema"), COMPARISON_SCHEMA)
    require_equal("Phase-15 records", first["records"], 200)
    require_equal("confirmatory records", second["records"], 200)
    first_rows = [
        {
            "target_id": str(row["target_id"]),
            "source_subset": "phase15_initial_200",
            "cohort_index": int(row["cohort_index"]),
            "dual_5plus5": row["dual_5plus5"],
            "product_10": row["product_10"],
            "edit_10": row["edit_10"],
        }
        for row in first["targets"]
    ]
    second_rows = [
        {
            **row,
            "target_id": str(row["target_id"]),
            "source_subset": "phase16_confirmatory_200",
        }
        for row in second["targets"]
    ]
    first_ids = {row["target_id"] for row in first_rows}
    second_ids = {row["target_id"] for row in second_rows}
    require_equal("subset target overlap", len(first_ids & second_ids), 0)
    rows = first_rows + second_rows
    require_equal("combined unique targets", len({row["target_id"] for row in rows}), 400)
    modes = ("dual_5plus5", "product_10", "edit_10")
    result = {
        "schema": "dgta-paroutes-candidate-budget-combined400-v1",
        "claim_policy": "POST_HOC_MATCHED_CANDIDATE_CONTROL_TWO_DISJOINT_SUBSETS",
        "records": len(rows),
        "source_hashes": {
            "phase15_initial_200": sha256_file(args.phase15_comparison),
            "phase16_confirmatory_200": sha256_file(args.confirm_comparison),
        },
        "validation": {
            "subset_records": [len(first_rows), len(second_rows)],
            "subset_target_overlap": 0,
            "combined_unique_targets": len(rows),
        },
        "modes": {mode: mode_summary(rows, mode) for mode in modes},
        "pairwise": {
            "dual_vs_product10": pairwise(rows, "dual_5plus5", "product_10"),
            "dual_vs_edit10": pairwise(rows, "dual_5plus5", "edit_10"),
            "product10_vs_edit10": pairwise(rows, "product_10", "edit_10"),
        },
        "targets": rows,
        "interpretation": {
            "scope": (
                "Two disjoint, outcome-independent SHA-selected 200-target subsets "
                "from the already completed Locked-1000 cohorts. The second subset "
                "was specified after observing the first subset."
            ),
            "candidate_budget": (
                "Dual generates up to 5+5 sequences; each single branch generates "
                "up to 10 sequences per expansion."
            ),
        },
    }
    atomic_json(args.output, result)
    print(json.dumps({key: result[key] for key in ("schema", "records", "validation", "modes", "pairwise", "interpretation")}, indent=2, ensure_ascii=False), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--cohort1-targets", type=Path, required=True)
    freeze.add_argument("--cohort1-records", type=int, default=500)
    freeze.add_argument("--cohort2-targets", type=Path, required=True)
    freeze.add_argument("--cohort2-records", type=int, default=500)
    freeze.add_argument("--phase14-manifest", type=Path, required=True)
    freeze.add_argument("--phase15-comparison", type=Path, required=True)
    freeze.add_argument("--stock", type=Path, required=True)
    freeze.add_argument("--model-manifest", type=Path, required=True)
    freeze.add_argument("--repo-root", type=Path, required=True)
    freeze.add_argument("--output-dir", type=Path, required=True)
    freeze.add_argument("--per-cohort", type=int, default=100)
    freeze.add_argument("--salt", default="dgta-paroutes-n5-candidate-budget-confirm-v1")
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
    compare.add_argument("--product10-summary", type=Path, required=True)
    compare.add_argument("--edit10-summary", type=Path, required=True)
    compare.add_argument("--dual-summary", type=Path, action="append", required=True)
    compare.add_argument("--repo-root", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    compare.set_defaults(func=command_compare)

    combine = subparsers.add_parser("combine")
    combine.add_argument("--phase15-comparison", type=Path, required=True)
    combine.add_argument("--confirm-comparison", type=Path, required=True)
    combine.add_argument("--output", type=Path, required=True)
    combine.set_defaults(func=command_combine)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
