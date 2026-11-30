#!/usr/bin/env python3
"""Freeze and compare the Locked-1000 matched-candidate branch control."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any


MANIFEST_SCHEMA = "dgta-paroutes-locked1000-candidate-budget-manifest-v1"
SUMMARY_SCHEMA = "dgta-paroutes-locked1000-candidate-budget-summary-v1"
PHASE14_MANIFEST_SCHEMA = "dgta-paroutes-locked1000-branch-ablation-manifest-v1"
PHASE14_COMPARISON_SCHEMA = "dgta-paroutes-locked1000-branch-ablation-comparison-v1"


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


def require_equal(label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise RuntimeError(f"{label} mismatch: actual={actual!r}, expected={expected!r}")


def generation_config(branch_mode: str, candidates: int, beams: int) -> dict[str, Any]:
    return {
        "atom_threshold": 0.85,
        "candidates_per_branch": candidates,
        "num_beams": beams,
        "max_input_length": 1024,
        "max_new_tokens": 256,
        "decoding": "deterministic_beam_search",
        "branch_mode": branch_mode,
        "probability_mode": "global_softmax",
        "branch_prior": {"global": 1.0},
        "probability_interpretation": "globally_normalized_probability",
    }


def cache_namespace(
    model_fingerprint: str, branch_mode: str, candidates: int, beams: int
) -> str:
    return stable_hash(
        {
            "manifest_fingerprint": model_fingerprint,
            "generation": generation_config(branch_mode, candidates, beams),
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


def command_freeze(args: argparse.Namespace) -> None:
    phase14 = load_json(args.phase14_manifest)
    require_equal("Phase-14 manifest schema", phase14.get("schema"), PHASE14_MANIFEST_SCHEMA)
    targets_record = phase14["assets"]["selected_targets"]
    targets_path = Path(targets_record["path"])
    for path in (targets_path, args.stock, args.model_manifest):
        if not path.is_file():
            raise FileNotFoundError(path)
    require_equal("selected target hash", sha256_file(targets_path), targets_record["sha256"])
    targets = read_jsonl(targets_path)
    require_equal("selected target records", len(targets), 200)
    require_equal("selected unique IDs", len({row["target_id"] for row in targets}), 200)
    require_equal("stock hash", sha256_file(args.stock), phase14["assets"]["stock"]["sha256"])
    require_equal(
        "model manifest hash",
        sha256_file(args.model_manifest),
        phase14["assets"]["model_manifest"]["sha256"],
    )
    model = load_json(args.model_manifest)
    require_equal(
        "model fingerprint",
        model["fingerprint"],
        phase14["assets"]["model_manifest"]["fingerprint"],
    )

    repo_root = args.repo_root.resolve()
    code_relpaths = [
        "experiments/weighted_astar_v1/single_step_expander.py",
        "experiments/weighted_astar_v1/weighted_astar.py",
        "experiments/weighted_astar_v1/run_weighted_astar_pilot.py",
        "experiments/weighted_astar_v1/locked1000_candidate_budget_protocol.py",
    ]
    code = {}
    for relative in code_relpaths:
        path = repo_root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        code[relative] = {"path": str(path), "sha256": sha256_file(path)}

    namespaces = {
        mode: cache_namespace(model["fingerprint"], mode, 10, 10)
        for mode in ("product", "edit")
    }
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "claim_policy": "POST_HOC_MATCHED_CANDIDATE_BUDGET_CONTROL",
        "purpose": (
            "Distinguish dual-branch complementarity from the effect of generating "
            "twice as many candidate sequences per expansion."
        ),
        "selection": {
            "definition": "Reuse exactly the frozen Phase-14 200-target subset.",
            "new_target_selection": False,
            "specified_after_phase14_results": True,
            "records": len(targets),
        },
        "assets": {
            "phase14_manifest": {
                "path": str(args.phase14_manifest),
                "sha256": sha256_file(args.phase14_manifest),
            },
            "targets": {
                "path": str(targets_path),
                "sha256": sha256_file(targets_path),
                "records": len(targets),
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
            "expected_cache_namespaces": namespaces,
            "matched_dual_reference": "Dual with 5 Product + 5 Edit sequences",
            "max_expansion_requests": 100,
            "max_depth": None,
            "time_limit_seconds": 300.0,
            "seed": 42,
        },
        "interpretation": {
            "matched_candidate_count": (
                "Product-10 and Edit-10 each generate up to 10 sequences per "
                "expansion, matching Dual-5+5's total of up to 10 sequences."
            ),
            "compute_scope": (
                "Equal generated-sequence count is closer to matched generation work "
                "but does not make adapter-switch overhead or token lengths identical."
            ),
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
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
    require_equal(
        "completed target IDs",
        [str(row["target_id"]) for row in raw["targets"]],
        target_ids,
    )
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
        "candidate_count": frozen["candidates_per_branch"],
        "num_beams": frozen["num_beams"],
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


def command_compare(args: argparse.Namespace) -> None:
    manifest = load_json(args.manifest)
    require_equal("manifest schema", manifest.get("schema"), MANIFEST_SCHEMA)
    validate_software(manifest, args.repo_root.resolve())
    phase14 = load_json(args.phase14_comparison)
    require_equal("Phase-14 comparison schema", phase14.get("schema"), PHASE14_COMPARISON_SCHEMA)
    require_equal("Phase-14 records", phase14["records"], 200)
    require_equal(
        "Phase-14 manifest hash",
        phase14["manifest"]["sha256"],
        manifest["assets"]["phase14_manifest"]["sha256"],
    )

    controls = {}
    for path, mode in ((args.product10_summary, "product"), (args.edit10_summary, "edit")):
        document = load_json(path)
        require_equal("control summary schema", document.get("schema"), SUMMARY_SCHEMA)
        require_equal("control branch", document["branch_mode"], mode)
        require_equal("control candidates", document["candidate_count"], 10)
        require_equal("control beams", document["num_beams"], 10)
        require_equal("control manifest hash", document["manifest"]["sha256"], sha256_file(args.manifest))
        controls[mode] = document

    phase14_index = {str(row["target_id"]): row for row in phase14["targets"]}
    product10_index = {str(row["target_id"]): row for row in controls["product"]["targets"]}
    edit10_index = {str(row["target_id"]): row for row in controls["edit"]["targets"]}
    target_ids = list(phase14_index)
    require_equal("Product-10 target set", set(product10_index), set(target_ids))
    require_equal("Edit-10 target set", set(edit10_index), set(target_ids))

    rows = []
    for target_id in target_ids:
        original = phase14_index[target_id]
        rows.append(
            {
                "target_id": target_id,
                "cohort_index": int(original["cohort_index"]),
                "dual_5plus5": original["dual"],
                "product_5": original["product"],
                "edit_5": original["edit"],
                "product_10": {
                    "success": bool(product10_index[target_id]["stock_connected"]),
                    "expansion_requests": int(product10_index[target_id]["expansion_requests"]),
                },
                "edit_10": {
                    "success": bool(edit10_index[target_id]["stock_connected"]),
                    "expansion_requests": int(edit10_index[target_id]["expansion_requests"]),
                },
            }
        )

    modes = ("dual_5plus5", "product_5", "edit_5", "product_10", "edit_10")
    result = {
        "schema": "dgta-paroutes-locked1000-candidate-budget-comparison-v1",
        "claim_policy": manifest["claim_policy"],
        "records": len(rows),
        "manifest": {"path": str(args.manifest), "sha256": sha256_file(args.manifest)},
        "source_hashes": {
            "phase14_comparison": sha256_file(args.phase14_comparison),
            "product_10": sha256_file(args.product10_summary),
            "edit_10": sha256_file(args.edit10_summary),
        },
        "modes": {mode: mode_summary(rows, mode) for mode in modes},
        "primary_pairwise": {
            "dual_5plus5_vs_product_10": pairwise(rows, "dual_5plus5", "product_10"),
            "dual_5plus5_vs_edit_10": pairwise(rows, "dual_5plus5", "edit_10"),
        },
        "candidate_count_effect": {
            "product_10_vs_product_5": pairwise(rows, "product_10", "product_5"),
            "edit_10_vs_edit_5": pairwise(rows, "edit_10", "edit_5"),
        },
        "targets": rows,
        "interpretation": manifest["interpretation"],
    }
    atomic_json(args.output, result)
    print(json.dumps({key: result[key] for key in ("schema", "records", "modes", "primary_pairwise", "candidate_count_effect", "interpretation")}, indent=2, ensure_ascii=False), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--phase14-manifest", type=Path, required=True)
    freeze.add_argument("--stock", type=Path, required=True)
    freeze.add_argument("--model-manifest", type=Path, required=True)
    freeze.add_argument("--repo-root", type=Path, required=True)
    freeze.add_argument("--output-dir", type=Path, required=True)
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
    compare.add_argument("--phase14-comparison", type=Path, required=True)
    compare.add_argument("--product10-summary", type=Path, required=True)
    compare.add_argument("--edit10-summary", type=Path, required=True)
    compare.add_argument("--repo-root", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    compare.set_defaults(func=command_compare)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
