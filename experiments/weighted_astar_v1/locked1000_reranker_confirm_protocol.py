#!/usr/bin/env python3
"""Confirm the reranker ablation on all 400 remaining Locked-1000 targets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import locked1000_reranker_ablation_protocol as common


MANIFEST_SCHEMA = "dgta-paroutes-reranker-confirm-manifest-v1"
SUMMARY_SCHEMA = "dgta-paroutes-reranker-confirm-summary-v1"
COMPARISON_SCHEMA = "dgta-paroutes-reranker-confirm-comparison-v1"
COMBINED_SCHEMA = "dgta-paroutes-reranker-ablation-combined600-v1"
CANDIDATE_EXCLUSION_SCHEMA = "dgta-paroutes-candidate-budget-combined400-v1"
PHASE17_SCHEMA = "dgta-paroutes-reranker-ablation-comparison-v1"


def command_freeze(args: argparse.Namespace) -> None:
    candidate_exclusion = common.load_json(args.candidate_exclusion)
    common.require_equal(
        "candidate exclusion schema",
        candidate_exclusion.get("schema"),
        CANDIDATE_EXCLUSION_SCHEMA,
    )
    common.require_equal("candidate exclusion records", candidate_exclusion.get("records"), 400)
    phase17 = common.load_json(args.phase17_comparison)
    common.require_equal("Phase-17 schema", phase17.get("schema"), PHASE17_SCHEMA)
    common.require_equal("Phase-17 records", phase17.get("records"), 200)
    candidate_ids = {str(row["target_id"]) for row in candidate_exclusion["targets"]}
    phase17_ids = {str(row["target_id"]) for row in phase17["targets"]}
    common.require_equal("candidate exclusion unique targets", len(candidate_ids), 400)
    common.require_equal("Phase-17 unique targets", len(phase17_ids), 200)
    common.require_equal("exclusion overlap", len(candidate_ids & phase17_ids), 0)
    excluded = candidate_ids | phase17_ids

    cohort1_all = common.read_jsonl(args.cohort1_targets)
    cohort2_all = common.read_jsonl(args.cohort2_targets)
    if len(cohort1_all) < args.cohort1_records:
        raise RuntimeError("Cohort-1 source is too short")
    common.require_equal("cohort-2 records", len(cohort2_all), args.cohort2_records)
    cohorts = [cohort1_all[: args.cohort1_records], cohort2_all]
    cohort_sets = [{str(row["target_id"]) for row in rows} for rows in cohorts]
    if cohort_sets[0] & cohort_sets[1]:
        raise RuntimeError("The two parent cohorts overlap")
    parent_ids = cohort_sets[0] | cohort_sets[1]
    common.require_equal("parent records", len(parent_ids), 1000)
    if not excluded <= parent_ids:
        raise RuntimeError("Excluded targets are not contained in the parent cohorts")

    selected = []
    reports = []
    for cohort_index, rows in enumerate(cohorts, 1):
        remaining = [row for row in rows if str(row["target_id"]) not in excluded]
        common.require_equal(
            f"cohort-{cohort_index} remaining records",
            len(remaining),
            args.expected_per_cohort,
        )
        remaining.sort(key=lambda row: (int(row.get("source_index", 0)), str(row["target_id"])))
        selected.extend(
            {**row, "ablation_cohort_index": cohort_index} for row in remaining
        )
        reports.append(
            {
                "cohort_index": cohort_index,
                "parent_records": len(rows),
                "excluded_records": len(rows) - len(remaining),
                "selected_records": len(remaining),
                "selected_target_ids": [str(row["target_id"]) for row in remaining],
            }
        )
    common.require_equal("selected records", len(selected), 2 * args.expected_per_cohort)
    selected_ids = {str(row["target_id"]) for row in selected}
    common.require_equal("selected/excluded overlap", len(selected_ids & excluded), 0)
    common.require_equal("full Locked-1000 partition", len(selected_ids | excluded), 1000)

    for path in (args.stock, args.model_manifest):
        if not path.is_file():
            raise FileNotFoundError(path)
    model = common.load_json(args.model_manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    targets_path = args.output_dir / "targets.jsonl"
    common.atomic_jsonl(targets_path, selected)

    repo_root = args.repo_root.resolve()
    code_relpaths = [
        "experiments/weighted_astar_v1/ranking_policies.py",
        "experiments/weighted_astar_v1/single_step_expander.py",
        "experiments/weighted_astar_v1/weighted_astar.py",
        "experiments/weighted_astar_v1/run_weighted_astar_pilot.py",
        "experiments/weighted_astar_v1/locked1000_reranker_ablation_protocol.py",
        "experiments/weighted_astar_v1/locked1000_reranker_confirm_protocol.py",
    ]
    code = {}
    for relative in code_relpaths:
        path = repo_root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        code[relative] = {"path": str(path), "sha256": common.sha256_file(path)}

    modes = {
        "learned_balanced": "learned_reranker",
        "generator_balanced": "generator_score",
    }
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "claim_policy": "POST_HOC_REMAINING400_RERANKER_CONFIRMATION",
        "purpose": (
            "Confirm the Phase-17 reranker result on every Locked-1000 target "
            "not used in the Phase-15/16 candidate control or Phase-17 ablation."
        ),
        "selection": {
            "method": "All remaining targets after set subtraction; no ranking or sampling.",
            "outcomes_used_for_selection": False,
            "specified_after_phase17_results": True,
            "cohorts": reports,
            "records": len(selected),
            "excluded_candidate_control_records": 400,
            "excluded_phase17_records": 200,
            "overlap_with_excluded": 0,
            "full_locked1000_partition_verified": True,
        },
        "assets": {
            "cohort1_targets": {
                "path": str(args.cohort1_targets),
                "sha256": common.sha256_file(args.cohort1_targets),
                "evaluated_prefix_records": args.cohort1_records,
            },
            "cohort2_targets": {
                "path": str(args.cohort2_targets),
                "sha256": common.sha256_file(args.cohort2_targets),
                "evaluated_records": args.cohort2_records,
            },
            "candidate_exclusion": {
                "path": str(args.candidate_exclusion),
                "sha256": common.sha256_file(args.candidate_exclusion),
                "records": 400,
            },
            "phase17_comparison": {
                "path": str(args.phase17_comparison),
                "sha256": common.sha256_file(args.phase17_comparison),
                "records": 200,
            },
            "targets": {
                "path": str(targets_path),
                "sha256": common.sha256_file(targets_path),
                "records": len(selected),
            },
            "stock": {"path": str(args.stock), "sha256": common.sha256_file(args.stock)},
            "model_manifest": {
                "path": str(args.model_manifest),
                "sha256": common.sha256_file(args.model_manifest),
                "fingerprint": model["fingerprint"],
            },
        },
        "software": {"code": code},
        "frozen_search": {
            "algorithm": "AND-state Weighted A*",
            "weight": 1.5,
            "heuristic": "complexity",
            "step_penalty": 0.0,
            "branch_mode": "dual",
            "probability_mode": "branch_balanced",
            "modes": modes,
            "candidates_per_branch": 5,
            "num_beams": 5,
            "expected_cache_namespaces": {
                mode: common.cache_namespace(model["fingerprint"], ranking)
                for mode, ranking in modes.items()
            },
            "main_reference": "reuse frozen learned-reranker global-softmax outcomes",
            "max_expansion_requests": 100,
            "max_depth": None,
            "time_limit_seconds": 300.0,
            "seed": 42,
        },
    }
    output = args.output_dir / "manifest.json"
    common.atomic_json(output, manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


def command_finalize(args: argparse.Namespace) -> None:
    manifest = common.load_json(args.manifest)
    common.require_equal("manifest schema", manifest.get("schema"), MANIFEST_SCHEMA)
    common.validate_software(manifest, args.repo_root.resolve())
    frozen = manifest["frozen_search"]
    if args.mode not in frozen["modes"]:
        raise RuntimeError(f"Unsupported mode: {args.mode}")
    ranking_mode = frozen["modes"][args.mode]
    assets = manifest["assets"]
    checks = {
        "targets": (common.sha256_file(args.targets), assets["targets"]["sha256"]),
        "stock": (common.sha256_file(args.stock), assets["stock"]["sha256"]),
        "model manifest": (
            common.sha256_file(args.model_manifest),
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
    targets = common.read_jsonl(args.targets)
    target_ids = [str(row["target_id"]) for row in targets]
    raw = common.load_json(args.raw_summary)
    common.require_equal("raw schema", raw.get("schema"), "dgta-weighted-astar-pilot-summary-v1")
    common.require_equal("completed records", raw["counts"]["completed"], len(target_ids))
    common.require_equal("completed IDs", [str(row["target_id"]) for row in raw["targets"]], target_ids)
    config = raw["run_config"]
    expected = {
        "weight": frozen["weight"],
        "heuristic": frozen["heuristic"],
        "step_penalty": frozen["step_penalty"],
        "branch_mode": frozen["branch_mode"],
        "probability_mode": frozen["probability_mode"],
        "ranking_mode": ranking_mode,
        "max_expansion_requests": frozen["max_expansion_requests"],
        "max_depth": frozen["max_depth"],
        "time_limit_seconds": frozen["time_limit_seconds"],
        "seed": frozen["seed"],
        "max_targets": len(target_ids),
        "targets_sha256": assets["targets"]["sha256"],
        "stock_sha256": assets["stock"]["sha256"],
        "manifest_fingerprint": assets["model_manifest"]["fingerprint"],
        "cache_namespace": frozen["expected_cache_namespaces"][args.mode],
    }
    config_mismatches = {
        key: {"actual": config.get(key), "locked": value}
        for key, value in expected.items()
        if config.get(key) != value
    }
    if config_mismatches:
        raise RuntimeError(f"Frozen run configuration mismatch: {config_mismatches}")
    common.require_equal("selected target order", config["selected_target_ids"], target_ids)
    result = {
        "schema": SUMMARY_SCHEMA,
        "claim_policy": manifest["claim_policy"],
        "mode": args.mode,
        "ranking_mode": ranking_mode,
        "probability_mode": frozen["probability_mode"],
        "manifest": {"path": str(args.manifest), "sha256": common.sha256_file(args.manifest)},
        "raw_summary": {"path": str(args.raw_summary), "sha256": common.sha256_file(args.raw_summary)},
        "run_config": config,
        "counts": raw["counts"],
        "rates": raw["rates"],
        "means": raw["means"],
        "totals": raw["totals"],
        "terminations": raw["terminations"],
        "targets": raw["targets"],
    }
    common.atomic_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


def command_compare(args: argparse.Namespace) -> None:
    manifest = common.load_json(args.manifest)
    common.require_equal("manifest schema", manifest.get("schema"), MANIFEST_SCHEMA)
    common.validate_software(manifest, args.repo_root.resolve())
    targets = common.read_jsonl(Path(manifest["assets"]["targets"]["path"]))
    target_ids = [str(row["target_id"]) for row in targets]
    target_set = set(target_ids)
    ablations = {}
    source_hashes: dict[str, Any] = {}
    for path, mode in (
        (args.learned_balanced_summary, "learned_balanced"),
        (args.generator_balanced_summary, "generator_balanced"),
    ):
        document = common.load_json(path)
        common.require_equal("ablation schema", document.get("schema"), SUMMARY_SCHEMA)
        common.require_equal("ablation mode", document["mode"], mode)
        common.require_equal("ablation manifest", document["manifest"]["sha256"], common.sha256_file(args.manifest))
        common.require_equal("ablation IDs", [str(row["target_id"]) for row in document["targets"]], target_ids)
        ablations[mode] = {str(row["target_id"]): row for row in document["targets"]}
        source_hashes[mode] = common.sha256_file(path)

    reference = {}
    reference_hashes = []
    for path in args.learned_global_summary:
        document = common.load_json(path)
        common.require_equal("reference schema", document.get("schema"), "dgta-weighted-astar-pilot-summary-v1")
        config = document["run_config"]
        common.require_equal("reference branch", config["branch_mode"], "dual")
        common.require_equal("reference probability", config["probability_mode"], "global_softmax")
        common.require_equal("reference request limit", config["max_expansion_requests"], 100)
        common.require_equal(
            "reference model fingerprint",
            config["manifest_fingerprint"],
            manifest["assets"]["model_manifest"]["fingerprint"],
        )
        reference_hashes.append({"path": str(path), "sha256": common.sha256_file(path)})
        for row in document["targets"]:
            target_id = str(row["target_id"])
            if target_id not in target_set:
                continue
            if target_id in reference:
                raise RuntimeError(f"Duplicate selected reference target: {target_id}")
            reference[target_id] = row
    common.require_equal("reference target set", set(reference), target_set)
    source_hashes["learned_global"] = reference_hashes

    rows = []
    for target in targets:
        target_id = str(target["target_id"])
        row = {
            "target_id": target_id,
            "cohort_index": int(target["ablation_cohort_index"]),
            "learned_global": {
                "success": bool(reference[target_id]["stock_connected"]),
                "expansion_requests": int(reference[target_id]["expansion_requests"]),
            },
        }
        for mode in ("learned_balanced", "generator_balanced"):
            row[mode] = {
                "success": bool(ablations[mode][target_id]["stock_connected"]),
                "expansion_requests": int(ablations[mode][target_id]["expansion_requests"]),
            }
        rows.append(row)
    result = comparison_document(
        rows,
        schema=COMPARISON_SCHEMA,
        claim_policy=manifest["claim_policy"],
        source_hashes=source_hashes,
    )
    result["manifest"] = {"path": str(args.manifest), "sha256": common.sha256_file(args.manifest)}
    result["interpretation"] = {
        "primary_controlled_contrast": (
            "learned_balanced versus generator_balanced holds candidate generation, "
            "branch normalization, and search budget fixed."
        ),
        "selection": "All 400 targets remaining after the prior disjoint component studies.",
    }
    common.atomic_json(args.output, result)
    print_compact(result)


def comparison_document(
    rows: list[dict[str, Any]],
    schema: str,
    claim_policy: str,
    source_hashes: dict[str, Any],
) -> dict[str, Any]:
    modes = ("learned_global", "learned_balanced", "generator_balanced")
    return {
        "schema": schema,
        "claim_policy": claim_policy,
        "records": len(rows),
        "source_hashes": source_hashes,
        "modes": {mode: common.mode_summary(rows, mode) for mode in modes},
        "pairwise": {
            "learned_balanced_vs_generator_balanced": common.pairwise(
                rows, "learned_balanced", "generator_balanced"
            ),
            "learned_global_vs_generator_balanced": common.pairwise(
                rows, "learned_global", "generator_balanced"
            ),
            "learned_global_vs_learned_balanced": common.pairwise(
                rows, "learned_global", "learned_balanced"
            ),
        },
        "targets": rows,
    }


def print_compact(result: dict[str, Any]) -> None:
    print(
        json.dumps(
            {key: result[key] for key in ("schema", "records", "modes", "pairwise")},
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )


def command_combine(args: argparse.Namespace) -> None:
    phase17 = common.load_json(args.phase17_comparison)
    confirm = common.load_json(args.confirm_comparison)
    common.require_equal("Phase-17 schema", phase17.get("schema"), PHASE17_SCHEMA)
    common.require_equal("confirm schema", confirm.get("schema"), COMPARISON_SCHEMA)
    common.require_equal("Phase-17 records", phase17.get("records"), 200)
    common.require_equal("confirm records", confirm.get("records"), 400)
    first_rows = [
        {**row, "source_subset": "phase17_initial_200"}
        for row in phase17["targets"]
    ]
    second_rows = [
        {**row, "source_subset": "phase18_remaining_400"}
        for row in confirm["targets"]
    ]
    first_ids = {str(row["target_id"]) for row in first_rows}
    second_ids = {str(row["target_id"]) for row in second_rows}
    common.require_equal("subset overlap", len(first_ids & second_ids), 0)
    rows = first_rows + second_rows
    common.require_equal("combined unique targets", len({str(row["target_id"]) for row in rows}), 600)
    result = comparison_document(
        rows,
        schema=COMBINED_SCHEMA,
        claim_policy="POST_HOC_RERANKER_ABLATION_TWO_DISJOINT_SUBSETS",
        source_hashes={
            "phase17_initial_200": common.sha256_file(args.phase17_comparison),
            "phase18_remaining_400": common.sha256_file(args.confirm_comparison),
        },
    )
    result["validation"] = {
        "subset_records": [200, 400],
        "subset_target_overlap": 0,
        "combined_unique_targets": 600,
    }
    result["interpretation"] = {
        "primary_controlled_contrast": "learned_balanced versus generator_balanced",
        "scope": (
            "All 600 Locked-1000 targets outside the separate 400-target "
            "candidate-budget study, evaluated as two disjoint subsets."
        ),
    }
    common.atomic_json(args.output, result)
    print_compact(result)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--cohort1-targets", type=Path, required=True)
    freeze.add_argument("--cohort1-records", type=int, default=500)
    freeze.add_argument("--cohort2-targets", type=Path, required=True)
    freeze.add_argument("--cohort2-records", type=int, default=500)
    freeze.add_argument("--candidate-exclusion", type=Path, required=True)
    freeze.add_argument("--phase17-comparison", type=Path, required=True)
    freeze.add_argument("--stock", type=Path, required=True)
    freeze.add_argument("--model-manifest", type=Path, required=True)
    freeze.add_argument("--repo-root", type=Path, required=True)
    freeze.add_argument("--output-dir", type=Path, required=True)
    freeze.add_argument("--expected-per-cohort", type=int, default=200)
    freeze.set_defaults(func=command_freeze)

    finalize = subparsers.add_parser("finalize")
    finalize.add_argument("--manifest", type=Path, required=True)
    finalize.add_argument("--targets", type=Path, required=True)
    finalize.add_argument("--stock", type=Path, required=True)
    finalize.add_argument("--model-manifest", type=Path, required=True)
    finalize.add_argument("--raw-summary", type=Path, required=True)
    finalize.add_argument("--mode", choices=("learned_balanced", "generator_balanced"), required=True)
    finalize.add_argument("--repo-root", type=Path, required=True)
    finalize.add_argument("--output", type=Path, required=True)
    finalize.set_defaults(func=command_finalize)

    compare = subparsers.add_parser("compare")
    compare.add_argument("--manifest", type=Path, required=True)
    compare.add_argument("--learned-balanced-summary", type=Path, required=True)
    compare.add_argument("--generator-balanced-summary", type=Path, required=True)
    compare.add_argument("--learned-global-summary", type=Path, action="append", required=True)
    compare.add_argument("--repo-root", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    compare.set_defaults(func=command_compare)

    combine = subparsers.add_parser("combine")
    combine.add_argument("--phase17-comparison", type=Path, required=True)
    combine.add_argument("--confirm-comparison", type=Path, required=True)
    combine.add_argument("--output", type=Path, required=True)
    combine.set_defaults(func=command_combine)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
