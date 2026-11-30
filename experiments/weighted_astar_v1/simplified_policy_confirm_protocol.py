#!/usr/bin/env python3
"""Freeze and compare a simplified policy on untouched PaRoutes targets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import locked1000_reranker_ablation_protocol as common


MANIFEST_SCHEMA = "dgta-paroutes-simplified-policy-confirm-manifest-v1"
SUMMARY_SCHEMA = "dgta-paroutes-simplified-policy-confirm-summary-v1"
COMPARISON_SCHEMA = "dgta-paroutes-simplified-policy-confirm-comparison-v1"
PARENT_SCHEMA = "dgta-paroutes-locked-search-eval-v1"
CLAIM_POLICY = "POST_HOC_PAROUTES_CONFIRMATORY_EVALUATION"


def generation_config(mode: str) -> dict[str, Any]:
    base = {
        "atom_threshold": 0.85,
        "candidates_per_branch": 5,
        "num_beams": 5,
        "max_input_length": 1024,
        "max_new_tokens": 256,
        "decoding": "deterministic_beam_search",
        "branch_mode": "dual",
    }
    if mode == "original_learned_global":
        return {
            **base,
            "probability_mode": "global_softmax",
            "ranking_mode": "learned_reranker",
            "branch_prior": {"global": 1.0},
            "probability_interpretation": "globally_normalized_probability",
        }
    if mode == "simplified_generator_balanced":
        return {
            **base,
            "probability_mode": "branch_balanced",
            "ranking_mode": "generator_score",
            "branch_prior": {"edit": 0.5, "product": 0.5},
            "probability_interpretation": (
                "equal_branch_mixture_of_generator_sequence_score_softmaxes"
            ),
        }
    raise ValueError(f"Unsupported mode: {mode}")


def cache_namespace(model_fingerprint: str, mode: str) -> str:
    return common.stable_hash(
        {
            "manifest_fingerprint": model_fingerprint,
            "generation": generation_config(mode),
        }
    )


def command_freeze(args: argparse.Namespace) -> None:
    parent_sha = common.sha256_file(args.parent_lock)
    common.require_equal(
        "parent lock SHA-256", parent_sha, args.expected_parent_lock_sha256.lower()
    )
    parent = common.load_json(args.parent_lock)
    common.require_equal("parent schema", parent.get("schema"), PARENT_SCHEMA)
    common.require_equal(
        "parent target SHA-256",
        common.sha256_file(args.parent_locked_targets),
        parent["assets"]["locked_targets"]["sha256"],
    )
    rows = common.read_jsonl(args.parent_locked_targets)
    common.require_equal("parent records", len(rows), args.expected_parent_records)
    common.require_equal(
        "manifest parent records",
        int(parent["assets"]["locked_targets"]["records"]),
        args.expected_parent_records,
    )
    ids = [str(row["target_id"]) for row in rows]
    common.require_equal("unique parent IDs", len(set(ids)), len(ids))
    stop = args.offset + args.records
    if stop > len(rows):
        raise RuntimeError("Requested confirmation slice exceeds parent targets")
    selected = [
        {**row, "parent_locked_position": position}
        for position, row in enumerate(rows[args.offset:stop], args.offset)
    ]
    selected_ids = {str(row["target_id"]) for row in selected}
    prior_ids = set(ids[: args.offset])
    common.require_equal("selected records", len(selected), args.records)
    common.require_equal("prior/selected overlap", len(prior_ids & selected_ids), 0)
    common.require_equal("selected unique IDs", len(selected_ids), args.records)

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
        "experiments/weighted_astar_v1/simplified_policy_confirm_protocol.py",
    ]
    code = {}
    for relative in code_relpaths:
        path = repo_root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        code[relative] = {"path": str(path), "sha256": common.sha256_file(path)}

    modes = ("original_learned_global", "simplified_generator_balanced")
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "claim_policy": CLAIM_POLICY,
        "purpose": (
            "Independently confirm the post-hoc simplified generator-balanced "
            "Stage-1 policy against the original learned-global Stage-1 policy."
        ),
        "selection": {
            "definition": (
                f"Parent locked-target source-order half-open interval "
                f"[{args.offset}, {stop})."
            ),
            "parent_locked_records": args.expected_parent_records,
            "previously_evaluated_prefix_records_excluded": args.offset,
            "records": args.records,
            "source_order_preserved": True,
            "selection_uses_only_preexisting_source_position": True,
            "outcomes_or_route_labels_inspected": False,
            "configuration_selected_after_phase18": True,
        },
        "assets": {
            "parent_lock": {"path": str(args.parent_lock), "sha256": parent_sha},
            "parent_locked_targets": {
                "path": str(args.parent_locked_targets),
                "sha256": common.sha256_file(args.parent_locked_targets),
                "records": args.expected_parent_records,
            },
            "targets": {
                "path": str(targets_path),
                "sha256": common.sha256_file(targets_path),
                "records": args.records,
                "first_parent_position": args.offset,
                "last_parent_position_inclusive": stop - 1,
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
            "modes": {mode: generation_config(mode) for mode in modes},
            "expected_cache_namespaces": {
                mode: cache_namespace(model["fingerprint"], mode) for mode in modes
            },
            "max_expansion_requests": 100,
            "max_depth": None,
            "time_limit_seconds": 300.0,
            "seed": 42,
        },
        "analysis": {
            "primary_contrast": (
                "simplified_generator_balanced minus original_learned_global"
            ),
            "statistics": "paired exact McNemar plus Wilson intervals",
            "interpretation": (
                "This is an independent confirmation of a configuration chosen "
                "after Phase-18; it is not part of the original locked main result."
            ),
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
    generation = frozen["modes"][args.mode]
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
        "claim_policy": CLAIM_POLICY,
        "weight": frozen["weight"],
        "heuristic": frozen["heuristic"],
        "step_penalty": frozen["step_penalty"],
        "branch_mode": frozen["branch_mode"],
        "probability_mode": generation["probability_mode"],
        "ranking_mode": generation["ranking_mode"],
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
        "claim_policy": CLAIM_POLICY,
        "mode": args.mode,
        "generation_config": generation,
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
    documents = {}
    source_hashes = {}
    for path, mode in (
        (args.original_summary, "original_learned_global"),
        (args.simplified_summary, "simplified_generator_balanced"),
    ):
        document = common.load_json(path)
        common.require_equal("summary schema", document.get("schema"), SUMMARY_SCHEMA)
        common.require_equal("summary mode", document["mode"], mode)
        common.require_equal("summary manifest", document["manifest"]["sha256"], common.sha256_file(args.manifest))
        common.require_equal("summary IDs", [str(row["target_id"]) for row in document["targets"]], target_ids)
        documents[mode] = {str(row["target_id"]): row for row in document["targets"]}
        source_hashes[mode] = common.sha256_file(path)

    rows = []
    for target in targets:
        target_id = str(target["target_id"])
        row = {
            "target_id": target_id,
            "parent_locked_position": int(target["parent_locked_position"]),
        }
        for mode in ("original_learned_global", "simplified_generator_balanced"):
            source = documents[mode][target_id]
            row[mode] = {
                "success": bool(source["stock_connected"]),
                "expansion_requests": int(source["expansion_requests"]),
            }
        rows.append(row)
    result = {
        "schema": COMPARISON_SCHEMA,
        "claim_policy": CLAIM_POLICY,
        "records": len(rows),
        "manifest": {"path": str(args.manifest), "sha256": common.sha256_file(args.manifest)},
        "source_hashes": source_hashes,
        "modes": {
            mode: common.mode_summary(rows, mode)
            for mode in ("original_learned_global", "simplified_generator_balanced")
        },
        "pairwise": {
            "simplified_vs_original": common.pairwise(
                rows, "simplified_generator_balanced", "original_learned_global"
            )
        },
        "targets": rows,
        "interpretation": manifest["analysis"],
    }
    common.atomic_json(args.output, result)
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
    freeze.add_argument("--parent-lock", type=Path, required=True)
    freeze.add_argument("--parent-locked-targets", type=Path, required=True)
    freeze.add_argument("--expected-parent-lock-sha256", required=True)
    freeze.add_argument("--expected-parent-records", type=int, default=9950)
    freeze.add_argument("--offset", type=int, default=1000)
    freeze.add_argument("--records", type=int, default=500)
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
    finalize.add_argument("--mode", choices=("original_learned_global", "simplified_generator_balanced"), required=True)
    finalize.add_argument("--repo-root", type=Path, required=True)
    finalize.add_argument("--output", type=Path, required=True)
    finalize.set_defaults(func=command_finalize)

    compare = subparsers.add_parser("compare")
    compare.add_argument("--manifest", type=Path, required=True)
    compare.add_argument("--original-summary", type=Path, required=True)
    compare.add_argument("--simplified-summary", type=Path, required=True)
    compare.add_argument("--repo-root", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    compare.set_defaults(func=command_compare)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
