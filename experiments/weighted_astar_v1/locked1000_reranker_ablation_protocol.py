#!/usr/bin/env python3
"""Freeze and compare a disjoint learned-reranker contribution ablation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any


MANIFEST_SCHEMA = "dgta-paroutes-reranker-ablation-manifest-v1"
SUMMARY_SCHEMA = "dgta-paroutes-reranker-ablation-summary-v1"
COMPARISON_SCHEMA = "dgta-paroutes-reranker-ablation-comparison-v1"
EXCLUSION_SCHEMA = "dgta-paroutes-candidate-budget-combined400-v1"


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


def selection_key(salt: str, cohort: int, row: dict[str, Any]) -> str:
    payload = "|".join(
        (salt, str(cohort), str(row["target_id"]), str(row["product_smiles"]))
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def generation_config(ranking_mode: str) -> dict[str, Any]:
    return {
        "atom_threshold": 0.85,
        "candidates_per_branch": 5,
        "num_beams": 5,
        "max_input_length": 1024,
        "max_new_tokens": 256,
        "decoding": "deterministic_beam_search",
        "branch_mode": "dual",
        "probability_mode": "branch_balanced",
        "ranking_mode": ranking_mode,
        "branch_prior": {"edit": 0.5, "product": 0.5},
        "probability_interpretation": (
            "equal_branch_mixture_of_generator_sequence_score_softmaxes"
            if ranking_mode == "generator_score"
            else "globally_normalized_probability"
        ),
    }


def cache_namespace(model_fingerprint: str, ranking_mode: str) -> str:
    return stable_hash(
        {
            "manifest_fingerprint": model_fingerprint,
            "generation": generation_config(ranking_mode),
        }
    )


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
    exclusion = load_json(args.exclusion_comparison)
    require_equal("exclusion schema", exclusion.get("schema"), EXCLUSION_SCHEMA)
    require_equal("excluded records", exclusion.get("records"), 400)
    excluded = {str(row["target_id"]) for row in exclusion["targets"]}
    require_equal("unique excluded targets", len(excluded), 400)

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
        raise RuntimeError("Excluded targets are not contained in the parent cohorts")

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
        require_equal(f"cohort-{cohort_index} selection", len(chosen), args.per_cohort)
        reports.append(
            {
                "cohort_index": cohort_index,
                "parent_records": len(rows),
                "excluded_records": len(rows) - len(available),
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
        raise RuntimeError("Reranker-ablation selection overlaps the excluded 400")

    for path in (args.stock, args.model_manifest):
        if not path.is_file():
            raise FileNotFoundError(path)
    model = load_json(args.model_manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    targets_path = args.output_dir / "targets.jsonl"
    atomic_jsonl(targets_path, selected)

    repo_root = args.repo_root.resolve()
    code_relpaths = [
        "experiments/weighted_astar_v1/ranking_policies.py",
        "experiments/weighted_astar_v1/single_step_expander.py",
        "experiments/weighted_astar_v1/weighted_astar.py",
        "experiments/weighted_astar_v1/run_weighted_astar_pilot.py",
        "experiments/weighted_astar_v1/locked1000_reranker_ablation_protocol.py",
    ]
    code = {}
    for relative in code_relpaths:
        path = repo_root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        code[relative] = {"path": str(path), "sha256": sha256_file(path)}

    modes = {
        "learned_balanced": "learned_reranker",
        "generator_balanced": "generator_score",
    }
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "claim_policy": "POST_HOC_DISJOINT_RERANKER_CONTRIBUTION_ABLATION",
        "purpose": (
            "Isolate the learned reranker contribution while holding the dual "
            "candidate set, branch-balanced normalization, and search budget fixed."
        ),
        "selection": {
            "method": "Lowest SHA-256 ranks after excluding all Phase-15/16 targets.",
            "salt": args.salt,
            "outcomes_used_for_selection": False,
            "specified_after_phase16_results": True,
            "cohorts": reports,
            "records": len(selected),
            "overlap_with_candidate_budget_400": 0,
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
            "exclusion_comparison": {
                "path": str(args.exclusion_comparison),
                "sha256": sha256_file(args.exclusion_comparison),
                "records": 400,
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
            "branch_mode": "dual",
            "probability_mode": "branch_balanced",
            "modes": modes,
            "candidates_per_branch": 5,
            "num_beams": 5,
            "expected_cache_namespaces": {
                mode: cache_namespace(model["fingerprint"], ranking)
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
    atomic_json(output, manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


def command_finalize(args: argparse.Namespace) -> None:
    manifest = load_json(args.manifest)
    require_equal("manifest schema", manifest.get("schema"), MANIFEST_SCHEMA)
    validate_software(manifest, args.repo_root.resolve())
    frozen = manifest["frozen_search"]
    if args.mode not in frozen["modes"]:
        raise RuntimeError(f"Unsupported mode: {args.mode}")
    ranking_mode = frozen["modes"][args.mode]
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
    require_equal("selected target order", config["selected_target_ids"], target_ids)
    result = {
        "schema": SUMMARY_SCHEMA,
        "claim_policy": manifest["claim_policy"],
        "mode": args.mode,
        "ranking_mode": ranking_mode,
        "probability_mode": frozen["probability_mode"],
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

    ablations = {}
    source_hashes = {}
    for path, mode in (
        (args.learned_balanced_summary, "learned_balanced"),
        (args.generator_balanced_summary, "generator_balanced"),
    ):
        document = load_json(path)
        require_equal("ablation schema", document.get("schema"), SUMMARY_SCHEMA)
        require_equal("ablation mode", document["mode"], mode)
        require_equal("ablation manifest", document["manifest"]["sha256"], sha256_file(args.manifest))
        require_equal("ablation IDs", [str(row["target_id"]) for row in document["targets"]], target_ids)
        ablations[mode] = {str(row["target_id"]): row for row in document["targets"]}
        source_hashes[mode] = sha256_file(path)

    reference = {}
    reference_hashes = []
    for path in args.learned_global_summary:
        document = load_json(path)
        require_equal("reference schema", document.get("schema"), "dgta-weighted-astar-pilot-summary-v1")
        config = document["run_config"]
        require_equal("reference branch", config["branch_mode"], "dual")
        require_equal("reference probability", config["probability_mode"], "global_softmax")
        require_equal("reference request limit", config["max_expansion_requests"], 100)
        require_equal(
            "reference model fingerprint",
            config["manifest_fingerprint"],
            manifest["assets"]["model_manifest"]["fingerprint"],
        )
        reference_hashes.append({"path": str(path), "sha256": sha256_file(path)})
        for row in document["targets"]:
            target_id = str(row["target_id"])
            if target_id not in target_set:
                continue
            if target_id in reference:
                raise RuntimeError(f"Duplicate selected reference target: {target_id}")
            reference[target_id] = row
    require_equal("reference target set", set(reference), target_set)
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

    modes = ("learned_global", "learned_balanced", "generator_balanced")
    result = {
        "schema": COMPARISON_SCHEMA,
        "claim_policy": manifest["claim_policy"],
        "records": len(rows),
        "manifest": {"path": str(args.manifest), "sha256": sha256_file(args.manifest)},
        "source_hashes": source_hashes,
        "modes": {mode: mode_summary(rows, mode) for mode in modes},
        "pairwise": {
            "learned_balanced_vs_generator_balanced": pairwise(
                rows, "learned_balanced", "generator_balanced"
            ),
            "learned_global_vs_generator_balanced": pairwise(
                rows, "learned_global", "generator_balanced"
            ),
            "learned_global_vs_learned_balanced": pairwise(
                rows, "learned_global", "learned_balanced"
            ),
        },
        "targets": rows,
        "interpretation": {
            "primary_controlled_contrast": (
                "learned_balanced versus generator_balanced holds candidate generation, "
                "branch normalization, and search budget fixed; only the scoring source changes."
            ),
            "main_system_reference": (
                "learned_global reuses frozen Stage-1 outcomes and is contextual rather than "
                "the primary controlled reranker contrast."
            ),
        },
    }
    atomic_json(args.output, result)
    print(
        json.dumps(
            {key: result[key] for key in ("schema", "records", "modes", "pairwise", "interpretation")},
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--cohort1-targets", type=Path, required=True)
    freeze.add_argument("--cohort1-records", type=int, default=500)
    freeze.add_argument("--cohort2-targets", type=Path, required=True)
    freeze.add_argument("--cohort2-records", type=int, default=500)
    freeze.add_argument("--exclusion-comparison", type=Path, required=True)
    freeze.add_argument("--stock", type=Path, required=True)
    freeze.add_argument("--model-manifest", type=Path, required=True)
    freeze.add_argument("--repo-root", type=Path, required=True)
    freeze.add_argument("--output-dir", type=Path, required=True)
    freeze.add_argument("--per-cohort", type=int, default=100)
    freeze.add_argument("--salt", default="dgta-paroutes-n5-reranker-ablation-v1")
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
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
