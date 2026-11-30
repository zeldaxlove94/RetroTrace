#!/usr/bin/env python3
"""Frozen post-hoc paired branch attribution on the fixed Confirmatory-500."""

from __future__ import annotations

import argparse
import copy
import json
import math
from collections import Counter
from pathlib import Path

import phase40_integrity_chembl_protocol as shared

sha = shared.sha
read_json = shared.read_json
read_rows = shared.read_rows
save_json = shared.save_json
require = shared.require
receipt = shared.receipt
stable_hash = shared.stable_hash

CLAIM = "PHASE41_POST_HOC_FILTERED_BRANCH_ATTRIBUTION_FIXED500"
SCHEMA = "dgta-phase41-filtered-branch-attribution-freeze-v1"
COMMON = {**shared.CONFIGURATION, "num_shards": 6}
CORE_HASHES = shared.CORE_HASHES
TARGET_SHA = "2e0bd9e0c8dcbbba55081e94b50667e064e07da886fa11107baa686764420e15"
STOCK_SHA = "199ec2d9fad0638c3ae53f2ea091dcd6bf9207a938b12ae1aa9429c37dd097af"
REFERENCE_SHA = "c30ecc880473f6f4bc3617c622eda0c0e6c875e237177d8c8cb3d5ad71c3a375"
PHASE40_SHA = "03c23c5ccd0bce665fe7ed47ef921bd9b252d14ff62448117d54787dca4824b1"
FILES = (
    "phase41_branch_ablation_protocol.py", "phase41_branch_expander.py",
    "run_phase41_branch_ablation.py", "smoke_test_phase41_branch_ablation.py",
    "run_phase41_branch_ablation_all.sh", "run_phase41_branch_ablation_shard.sh",
    "combine_phase41_branch_ablation.sh", "PHASE41_FILTERED_BRANCH_ABLATION_README.md",
)
ARMS = ("product", "edit")


def generation(arm: str) -> dict:
    if arm not in ARMS:
        raise RuntimeError(f"Unknown new arm: {arm}")
    return {**copy.deepcopy(shared.GENERATION), "branch_mode": arm,
            "candidates_per_branch": 10, "num_beams": 10,
            "branch_prior": {arm: 1.0}, "candidate_integrity_filter": shared.INTEGRITY_FILTER,
            "component_ablation": {"phase": 41, "arm": arm,
                                    "dgta_prediction_used": arm == "edit",
                                    "learned_reranker_used": False}}


def namespace(fingerprint: str, arm: str) -> str:
    return stable_hash({"manifest_fingerprint": fingerprint, "generation": generation(arm)})


def freeze(base: Path, stock: Path, model: Path, phase40: Path) -> dict:
    targets = base / "targets.jsonl"
    reference_path = base / "phase36_integrity_v1_6shards" / "weighted_astar" / "summary.json"
    for label, path, expected in (("targets", targets, TARGET_SHA), ("stock", stock, STOCK_SHA),
                                  ("model", model, shared.ASSET_HASHES["model_manifest"]),
                                  ("Dual reference", reference_path, REFERENCE_SHA), ("Phase 40", phase40, PHASE40_SHA)):
        require(f"Frozen {label} SHA256", sha(path), expected)
    phase40_doc = read_json(phase40)
    require("Phase-40 completion", phase40_doc["results"]["all"]["records"], 1000)
    target_rows = read_rows(targets)
    ids = [r["target_id"] for r in target_rows]
    require("Unique fixed targets", len(set(ids)), 500)
    require("Fixed target count", len(ids), 500)
    reference = read_json(reference_path)
    require("Reference schema", reference["schema"], "dgta-phase36-integrity-confirmatory500-combined-v1")
    require("Reference target order", [r["target_id"] for r in reference["targets"]], ids)
    require("Reference successes", sum(r["success"] for r in reference["targets"]), 296)
    require("Reference requests", sum(r["expansion_requests"] for r in reference["targets"]), 25569)
    for key, value in COMMON.items():
        require(f"Reference policy {key}", reference["configuration"].get(key), value)
    here = Path(__file__).resolve().parent
    for name, expected in CORE_HASHES.items():
        require(f"Historical core {name}", sha(here / name), expected)
    reference_records = []
    for i, target in enumerate(target_rows):
        source = reference["sources"]["shards"][i % 6]
        source_path = Path(source["path"])
        if i < 6:
            require(f"Reference shard {i} hash", sha(source_path), source["sha256"])
        raw_path = source_path.parent / "targets" / f"{target['target_id']}.json"
        record = read_json(raw_path)
        require("Reference raw identity", record["target"]["target_id"], target["target_id"])
        require("Reference raw success", record["result"]["success"], reference["targets"][i]["success"])
        require("Reference raw requests", record["result"]["metrics"]["expansion_requests"], reference["targets"][i]["expansion_requests"])
        reference_records.append({"target_id": target["target_id"], **receipt(raw_path)})
    fingerprint = read_json(model)["fingerprint"]
    software = {name: receipt(here / name) for name in (*CORE_HASHES, "phase40_integrity_chembl_protocol.py", *FILES)}
    manifest = {
        "schema": SCHEMA, "claim_policy": CLAIM,
        "assets": {"targets": receipt(targets), "stock": receipt(stock),
                   "model_manifest": {**receipt(model), "fingerprint": fingerprint}},
        "reference": {"summary": receipt(reference_path), "raw_records": reference_records,
                      "policy": "Reuse frozen Phase-36 Dual-5+5; never replace after viewing ablation outcomes."},
        "completed_main_benchmark": receipt(phase40), "common": COMMON,
        "arms": {arm: {"generation": generation(arm), "cache_namespace": namespace(fingerprint, arm)} for arm in ARMS},
        "software": software,
        "execution": {"gpu_default": 0, "processes_per_gpu": 3, "num_shards": 6,
                      "arm_order": list(ARMS), "batches": [[0, 1, 2], [3, 4, 5]],
                      "legacy_cache_policy": "disabled; Dual-5 raw generations cannot substitute for single-branch Beam-10",
                      "smoke": "first source-order target per arm, isolated outputs/cache, no outcome-based selection"},
        "analysis": {"primary_comparisons": ["dual_vs_product", "dual_vs_edit"],
                     "test": "two-sided exact McNemar; Holm across exactly two comparisons",
                     "sequence_cap": "10 generated sequences per expansion; valid unique candidates and compute are not matched",
                     "claims": "Marginal contribution of the DGTA-guided Edit branch as a package and branch complementarity; not the isolated effect of typed edits.",
                     "limitations": "Previously evaluated target cohort; reused Dual reference has different cache exposure. Report cache/timeout diagnostics and nominal 100-request/300-second budgets. No equal-runtime, equal-compute or independent prospective-confirmation claim."},
    }
    path = base / "phase41_branch_ablation_v1" / "freeze_manifest.json"
    save_json(path, manifest, frozen=True)
    return manifest


def validate(path: Path) -> dict:
    m = read_json(path)
    require("Manifest schema", m["schema"], SCHEMA)
    require("Claim", m["claim_policy"], CLAIM)
    require("Frozen search", m["common"], COMMON)
    require("New arms", set(m["arms"]), set(ARMS))
    for arm in ARMS:
        require("Arm generation", m["arms"][arm]["generation"], generation(arm))
        require("Arm namespace", m["arms"][arm]["cache_namespace"], namespace(m["assets"]["model_manifest"]["fingerprint"], arm))
    for item in m["assets"].values():
        require("Asset changed", sha(Path(item["path"])), item["sha256"])
    for name, item in m["software"].items():
        require(f"Software changed {name}", sha(Path(__file__).with_name(name)), item["sha256"])
    require("Reference changed", sha(Path(m["reference"]["summary"]["path"])), m["reference"]["summary"]["sha256"])
    return m


def run_config(path: Path, manifest: dict, arm: str, shard: int, role: str) -> dict:
    if arm not in ARMS or shard not in range(6) or role not in ("full", "smoke"):
        raise RuntimeError("Invalid arm, shard or role")
    rows = read_rows(Path(manifest["assets"]["targets"]["path"]))
    selected = rows[:1] if role == "smoke" else rows[shard::6]
    config = {**COMMON, "branch_mode": arm, "claim_policy": CLAIM,
              "role": role, "shard_index": shard, "num_shards": 6,
              "selected_target_ids": [r["target_id"] for r in selected],
              "freeze_sha256": sha(path), "generation": generation(arm),
              "cache_namespace": manifest["arms"][arm]["cache_namespace"],
              "dgta_prediction_used": arm == "edit", "legacy_raw_cache_reused": False}
    config["run_fingerprint"] = stable_hash(config)
    return config


def paths(path: Path, arm: str, shard: int, role: str = "full") -> dict:
    if role == "smoke":
        root = path.parent / "smoke" / arm
    else:
        root = path.parent / arm / f"shard_{shard}_of_6"
    return {"output": root / "raw_runner", "cache": root / "cache",
            "disabled_legacy": root / "unused_legacy_cache"}


def validate_rows(path: Path, manifest: dict, arm: str, shard: int, role: str = "full") -> list[dict]:
    locations = paths(path, arm, shard, role)
    summary = read_json(locations["output"] / "summary.json")
    config = run_config(path, manifest, arm, shard, role)
    require("Runner schema", summary["schema"], "dgta-phase41-branch-shard-summary-v1")
    require("Runner config", summary["run_config"], config)
    expected_ids = config["selected_target_ids"]
    require("Completed count", summary["counts"]["completed"], len(expected_ids))
    require("Target order", [r["target_id"] for r in summary["targets"]], expected_ids)
    for row in summary["targets"]:
        record = read_json(locations["output"] / "targets" / f"{row['target_id']}.json")
        require("Resume fingerprint", record["run_fingerprint"], config["run_fingerprint"])
        require("Raw target ID", record["target"]["target_id"], row["target_id"])
        result = record["result"]
        for key in ("success", "termination", "integrity_filter_metrics", "candidate_metrics"):
            require(f"Raw/summary {key}", result[key], row[key])
        requests = result["metrics"]["expansion_requests"]
        require("Raw requests", row["expansion_requests"], requests)
        if type(requests) is not int or not 0 <= requests <= 100:
            raise RuntimeError("Request budget violated")
        require("Raw elapsed", row["elapsed_seconds"], result["metrics"]["elapsed_seconds"])
        if type(row["success"]) is not bool or not math.isfinite(row["elapsed_seconds"]) or row["elapsed_seconds"] < 0:
            raise RuntimeError("Invalid result values")
        if row["success"]:
            require("Successful termination", row["termination"], "success")
            require("Success frontier", result["remaining_unsolved"], [])
            require("Reaction count", row["reaction_count"], len(result["route"]))
            require("Raw reaction count", result["route_reactions"], row["reaction_count"])
        require("Legacy raw reuse disabled", row["integrity_filter_metrics"]["legacy_raw_cache_hits"], 0)
        cm = row["candidate_metrics"]
        require("Candidate expansion count", cm["expansion_appearances"], requests)
        require("Ten generated sequences per request", cm["generated_sequences_considered"], 10 * requests)
        if not 0 <= cm["accepted_unique_actions_considered"] <= cm["unique_valid_precursors_considered"] <= cm["valid_sequences_considered"] <= 10 * requests:
            raise RuntimeError("Invalid candidate accounting")
        if arm == "product":
            require("Product-only DGTA forwards", cm["dgta_forward_calls"], 0)
        else:
            require("Edit DGTA forward accounting", cm["dgta_forward_calls"], requests - row["integrity_filter_metrics"]["filtered_cache_hits"])
    return summary["targets"]


def summarize(rows: list[dict]) -> dict:
    success = [r for r in rows if r["success"]]
    requests = sum(r["expansion_requests"] for r in rows)
    keys = ("filtered_cache_hits", "legacy_raw_cache_hits", "raw_branch_candidates", "rejected_branch_candidates")
    candidate_keys = sorted({k for r in rows for k in r.get("candidate_metrics", {})})
    return {"records": len(rows), "successes": len(success), "success_rate": len(success) / len(rows),
            "wilson_95ci": shared.wilson(len(success), len(rows)),
            "logical_requests": requests, "mean_requests": requests / len(rows),
            "successes_per_1000_requests": 1000 * len(success) / requests if requests else None,
            "terminations": dict(sorted(Counter(r["termination"] for r in rows).items())),
            "mean_reactions_success": sum(r["reaction_count"] for r in success) / len(success) if success else None,
            "summed_target_search_seconds": sum(r["elapsed_seconds"] for r in rows),
            "integrity_filter_totals": {k: sum(r["integrity_filter_metrics"][k] for r in rows) for k in keys},
            "candidate_totals": {k: sum(r["candidate_metrics"][k] for r in rows) for k in candidate_keys} if candidate_keys else None}


def pairwise(first: list[dict], second: list[dict]) -> dict:
    require("Paired target order", [r["target_id"] for r in first], [r["target_id"] for r in second])
    both = sum(a["success"] and b["success"] for a, b in zip(first, second))
    a_only = sum(a["success"] and not b["success"] for a, b in zip(first, second))
    b_only = sum(b["success"] and not a["success"] for a, b in zip(first, second))
    n = a_only + b_only
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(a_only, b_only) + 1)) / 2**n) if n else 1.0
    difference = sum(a["expansion_requests"] - b["expansion_requests"] for a, b in zip(first, second))
    return {"both_success": both, "dual_only": a_only, "single_only": b_only,
            "neither_success": len(first) - both - a_only - b_only,
            "success_difference_pp": 100 * (a_only - b_only) / len(first),
            "exact_mcnemar_p": p, "request_difference_dual_minus_single": difference,
            "mean_request_difference_dual_minus_single": difference / len(first)}


def holm(values: dict[str, float]) -> dict[str, float]:
    output = {}
    running = 0.0
    for rank, (name, value) in enumerate(sorted(values.items(), key=lambda item: item[1])):
        running = max(running, min(1.0, (len(values) - rank) * value))
        output[name] = running
    return output


def combine(path: Path) -> dict:
    manifest = validate(path)
    reference = read_json(Path(manifest["reference"]["summary"]["path"]))
    outcomes = {"dual": reference["targets"]}
    targets = read_rows(Path(manifest["assets"]["targets"]["path"]))
    sources = []
    for item in manifest["reference"]["raw_records"]:
        require("Frozen reference raw record", sha(Path(item["path"])), item["sha256"])
    for arm in ARMS:
        by_id = {}
        for shard in range(6):
            rows = validate_rows(path, manifest, arm, shard)
            sources.append({"arm": arm, "shard": shard, **receipt(paths(path, arm, shard)["output"] / "summary.json")})
            for row in rows:
                if row["target_id"] in by_id:
                    raise RuntimeError("Duplicate target result")
                by_id[row["target_id"]] = row
        outcomes[arm] = [by_id[t["target_id"]] for t in targets]
        require("500-target arm coverage", len(outcomes[arm]), 500)
    tests = {f"dual_vs_{arm}": pairwise(outcomes["dual"], outcomes[arm]) for arm in ARMS}
    adjusted = holm({name: result["exact_mcnemar_p"] for name, result in tests.items()})
    for name in tests:
        tests[name]["holm_adjusted_p"] = adjusted[name]
    output = {"schema": "dgta-phase41-filtered-branch-attribution-comparison-v1", "claim_policy": CLAIM,
              "manifest": receipt(path), "sources": sources,
              "methods": {arm: summarize(rows) for arm, rows in outcomes.items()},
              "pairwise": tests, "interpretation": manifest["analysis"],
              "candidate_metric_note": "New-arm candidate counters include cached expansion appearances. Frozen Dual has raw/rejected metrics but no newly introduced valid/unique counters; null is unavailable, not zero."}
    paired = [{"target_id": t["target_id"], **{arm: outcomes[arm][i] for arm in outcomes}} for i, t in enumerate(targets)]
    shared.atomic_text(path.parent / "per_target.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in paired))
    save_json(path.parent / "paired_comparison.json", output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("freeze", "combine"))
    parser.add_argument("--base", type=Path, default=Path("work/weighted_astar_paroutes_n5/simplified_confirm500_v1"))
    parser.add_argument("--stock", type=Path, default=Path("/home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt"))
    parser.add_argument("--model", type=Path, default=Path("work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json"))
    parser.add_argument("--phase40", type=Path, default=Path("work/weighted_astar_chembl1000_v1/phase40_integrity_v1/summary.json"))
    args = parser.parse_args()
    output = (freeze(args.base, args.stock, args.model, args.phase40) if args.command == "freeze"
              else combine(args.base / "phase41_branch_ablation_v1" / "freeze_manifest.json"))
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
