#!/usr/bin/env python3
"""Freeze and strictly combine the integrity-corrected ChEMBL-1000 run.

All preflight and aggregation code is standard-library only. The frozen
Phase-36 runner and its model/search implementation are left unchanged.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any


SCHEMA = "dgta-phase40-integrity-chembl1000-freeze-v1"
CLAIM = "PHASE36_INTEGRITY_CORRECTED_CHEMBL1000_FINAL"
SMOKE_CLAIM = "PHASE36_INTEGRITY_ENGINEERING_SMOKE_ONLY"
RUNNER_SCHEMA = "dgta-phase36-integrity-weighted-astar-summary-v1"
NUM_SHARDS = 12
RECORDS = 1000
CONFIGURATION = {
    "weight": 1.5, "heuristic": "complexity", "step_penalty": 0.0,
    "max_expansions": 100, "max_expansion_requests": 100, "max_depth": None,
    "time_limit_seconds": 300.0, "seed": 42, "num_shards": NUM_SHARDS,
    "branch_mode": "dual", "probability_mode": "branch_balanced",
    "ranking_mode": "generator_score", "integrity_mode": "heavy_element_conservation_v1",
}
GENERATION = {
    "atom_threshold": 0.85, "candidates_per_branch": 5, "num_beams": 5,
    "max_input_length": 1024, "max_new_tokens": 256,
    "decoding": "deterministic_beam_search", "branch_mode": "dual",
    "probability_mode": "branch_balanced", "ranking_mode": "generator_score",
    "branch_prior": {"edit": 0.5, "product": 0.5},
    "probability_interpretation": "equal_branch_mixture_of_generator_sequence_score_softmaxes",
}
INTEGRITY_FILTER = {
    "name": "heavy_element_conservation", "version": 1,
    "rule": "For every non-hydrogen element, the summed precursor atom count must be at least the product atom count.",
    "interpretation": "Necessary atom-source condition only; passing does not establish reaction feasibility or experimental validity.",
}
CORE_HASHES = {
    "run_integrity_weighted_astar_pilot.py": "a662a54b4cbe9f7226ca632f53e9e1c1857b1565d5c9fa3cddbe992f3484d1f9",
    "integrity_expander.py": "1fa82a5d34cc9f24ec6b4d1b81c4be58477946a91e95024c421afb5442c1fbf2",
    "single_step_expander.py": "32786e7fd311126ed2cbca583b4d1e550370afa4f7736fddd1ffc6f8e121431e",
    "weighted_astar.py": "61d3ebdad3c4f2ee9de0957c8b4e7f2f92806fd2e91422e5ca9f1d829e04d29c",
    "ranking_policies.py": "0b6dbc90393d685365a90e7c049c73f4969d6da96a0ff1f746c22d954365c119",
}
PACKAGE_FILES = (
    "phase40_integrity_chembl_protocol.py", "run_phase40_integrity_chembl_wrapper.py",
    "smoke_test_phase40_integrity_chembl.py", "run_freeze_phase40_integrity_chembl.sh",
    "run_phase40_integrity_chembl_smoke.sh", "run_phase40_integrity_chembl_shard.sh",
    "run_phase40_integrity_chembl_gpu.sh", "run_phase40_integrity_chembl_all.sh",
    "combine_phase40_integrity_chembl.sh", "PHASE40_INTEGRITY_CHEMBL1000_README.md",
)
ASSET_HASHES = {
    "targets": "8c146301b945296e48e2ebd7facf0c68954bf8b096855eb13e452a6aa8c5a872",
    "stock": "92b490c76e741212c82e177b22a89687aab0e53c4c78772aed333e540d0e38d8",
    "training_products": "8e60b843e929253f5fd0ea77fcc1e73004ab2b8b2592517521f95e8494a0106d",
    "model_manifest": "071a69cd71bf932db9ca51e696e60de1c5ff01669e21f57dd4ff9dce164b0d9d",
}
OLD_FREEZE_SHA = "313b8099f6942f607b6e337dba03aac347a13469befb0cf34d35bdcc596c0f93"
OLD_SUMMARY_SHA = "717a3abf845bd2b959138000a0e3fb428b34dce00cf1d7b71414b41560c71042"
PHASE39_FREEZE_SHA = "1750ba7499b364af442777686e437bc55fea60d425e5423296c02cc008792cfc"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_json(path: Path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"Expected JSON object: {path}")
    return value


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def require(label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise RuntimeError(f"{label}: expected={expected!r}; observed={actual!r}")


def receipt(path: Path) -> dict:
    return {"path": str(path), "sha256": sha(path)}


def atomic_text(path: Path, text: str, frozen: bool = False) -> None:
    payload = text.encode("utf-8")
    if frozen and path.exists():
        require(f"Immutable frozen file {path}", path.read_bytes(), payload)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def save_json(path: Path, value: Any, frozen: bool = False) -> None:
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", frozen)


def namespaces(fingerprint: str) -> dict[str, str]:
    filtered = {**copy.deepcopy(GENERATION), "candidate_integrity_filter": INTEGRITY_FILTER}
    return {
        "legacy": stable_hash({"manifest_fingerprint": fingerprint, "generation": GENERATION}),
        "filtered": stable_hash({"manifest_fingerprint": fingerprint, "generation": filtered}),
    }


def freeze(chembl_root: Path, paroutes_root: Path, model_path: Path, output: Path) -> dict:
    old_freeze_path = chembl_root / "freeze_manifest.json"
    old_summary_path = chembl_root / "full1000_summary.json"
    require("Phase-34 freeze SHA256", sha(old_freeze_path), OLD_FREEZE_SHA)
    require("Phase-34 full summary SHA256", sha(old_summary_path), OLD_SUMMARY_SHA)
    old = read_json(old_freeze_path)
    old_summary = read_json(old_summary_path)
    require("Phase-34 schema", old["schema"], "dgta-phase34-chembl1000-freeze-v1")
    require("Phase-34 full coverage", old_summary["results"]["all"]["records"], RECORDS)
    assets = {}
    for name, expected in ASSET_HASHES.items():
        path = model_path if name == "model_manifest" else Path(old["assets"][name]["path"])
        require(f"{name} hash", sha(path), expected)
        assets[name] = {**old["assets"][name], "path": str(path), "sha256": expected}
    targets = read_rows(Path(assets["targets"]["path"]))
    require("target IDs/order", [r["target_id"] for r in targets], [f"chembl-1000-{i:04d}" for i in range(RECORDS)])
    require("unique products", len({r["product_smiles"] for r in targets}), RECORDS)
    overlap = old["training_overlap"]
    require("training overlap count", overlap["count"], 1)
    require("training overlap IDs", len(set(overlap["target_ids"])), 1)
    if not set(overlap["target_ids"]).issubset({r["target_id"] for r in targets}):
        raise RuntimeError("Training overlap ID is absent from targets")
    smoke_id = old["assets"]["smoke_target"]["target_id"]
    if smoke_id not in {r["target_id"] for r in targets}:
        raise RuntimeError("Frozen engineering-smoke target is missing")
    phase39_path = paroutes_root / "phase39_integrity_fallback_v1" / "summary.json"
    phase39 = read_json(phase39_path)
    require("Phase-39 completion schema", phase39["schema"], "dgta-phase39-integrity-full-n5-cascade-summary-v1")
    require("Phase-39 freeze", phase39["manifest"]["sha256"], PHASE39_FREEZE_SHA)
    require("Phase-39 records", phase39["results"]["records"], 10000)
    phase39_rows_path = phase39_path.with_name("per_target.jsonl")
    phase39_rows = read_rows(phase39_rows_path)
    require("Phase-39 target coverage", [r["target_id"] for r in phase39_rows], [f"paroutes-n5-{i:05d}" for i in range(10000)])
    require("Phase-39 successes", sum(r["success"] is True for r in phase39_rows), phase39["results"]["heavy_element_conserved_stock_connected_routes"])
    sources = []
    fingerprint = read_json(model_path)["fingerprint"]
    require("Frozen model fingerprint", assets["model_manifest"]["fingerprint"], fingerprint)
    require("Historical shard count", len(old_summary["sources"]["shards"]), 4)
    ns = namespaces(fingerprint)
    for index in range(4):
        source = chembl_root / "full1000" / "stage1" / f"shard_{index}_of_4"
        summary_path = source / "raw_runner" / "summary.json"
        declared = old_summary["sources"]["shards"][index]
        require("Historical source shard order", declared["shard"], index)
        require(f"legacy shard {index} hash", sha(summary_path), declared["sha256"])
        config = read_json(summary_path)["run_config"]
        require("legacy cache namespace", config["cache_namespace"], ns["legacy"])
        cache = source / "cache"
        if not (cache / ns["legacy"]).is_dir():
            raise RuntimeError(f"Missing historical raw namespace: {cache / ns['legacy']}")
        sources.append({"shard": index, "summary": receipt(summary_path), "cache": str(cache)})
    here = Path(__file__).resolve().parent
    for name, expected in CORE_HASHES.items():
        require(f"Frozen core {name}", sha(here / name), expected)
    software = {name: receipt(here / name) for name in (*CORE_HASHES, *PACKAGE_FILES)}
    manifest = {
        "schema": SCHEMA, "claim_policy": CLAIM,
        "purpose": "Integrity-corrected zero-retuning ChEMBL-1000 Stage-1 generalization evaluation.",
        "sources": {"phase34_freeze": receipt(old_freeze_path), "phase34_summary": receipt(old_summary_path),
                    "phase39_summary": receipt(phase39_path), "phase39_per_target": receipt(phase39_rows_path)},
        "assets": assets, "training_overlap": overlap, "smoke_target_id": smoke_id,
        "configuration": CONFIGURATION,
        "generation": GENERATION, "integrity_filter": INTEGRITY_FILTER,
        "namespaces": ns, "legacy_raw_cache": {"sources": sources,
            "mapping": [{"shard": s, "legacy_shard": s % 4} for s in range(NUM_SHARDS)],
            "reuse_scope": "raw_branch_candidates_only", "legacy_actions_reused": False},
        "software": software,
        "execution": {"gpu_default": 0, "processes_per_gpu": 3,
                      "batches": [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]],
                      "cache_policy": "isolated_filtered_per_shard_persistent_cache",
                      "smoke_cache_policy": "isolated_and_never_copied_to_formal_cache"},
        "analysis_policy": "All 1000 targets retained; report all/999 non-overlap/1 overlap; no retuning or outcome-dependent selection. Stage 1 only; no automatic fallback.",
    }
    save_json(output, manifest, frozen=True)
    return manifest


def validate(manifest_path: Path, *, full_assets: bool = False) -> dict:
    manifest = read_json(manifest_path)
    require("Phase-40 manifest schema", manifest["schema"], SCHEMA)
    require("Phase-40 claim", manifest["claim_policy"], CLAIM)
    require("Frozen Phase-40 configuration", manifest["configuration"], CONFIGURATION)
    require("Frozen Phase-40 generation", manifest["generation"], GENERATION)
    require("Frozen Phase-40 filter", manifest["integrity_filter"], INTEGRITY_FILTER)
    require("Frozen Phase-40 execution", manifest["execution"]["processes_per_gpu"], 3)
    here = Path(__file__).resolve().parent
    for name, item in manifest["software"].items():
        require(f"Software changed: {name}", sha(here / name), item["sha256"])
    for name in (ASSET_HASHES if full_assets else ("targets", "model_manifest")):
        item = manifest["assets"][name]
        require(f"Frozen asset changed: {name}", sha(Path(item["path"])), item["sha256"])
    return manifest


def run_paths(manifest_path: Path, manifest: dict, shard: int, role: str = "full") -> dict:
    root = manifest_path.parent
    if role == "smoke":
        shard = next(i for i in range(RECORDS) if f"chembl-1000-{i:04d}" == manifest["smoke_target_id"])
        output = root / "smoke" / "raw_runner"
        cache = root / "smoke" / "cache"
    else:
        if shard not in range(NUM_SHARDS):
            raise RuntimeError("Phase 40 requires shard 0..11")
        output = root / "stage1" / f"shard_{shard}_of_{NUM_SHARDS}" / "raw_runner"
        cache = root / "cache" / f"shard_{shard}_of_{NUM_SHARDS}"
    return {"output": output, "cache": cache,
            "legacy_cache": Path(manifest["legacy_raw_cache"]["sources"][shard % 4]["cache"])}


def check_summary(manifest_path: Path, manifest: dict, document: dict, shard: int, role: str = "full") -> list[dict]:
    targets = read_rows(Path(manifest["assets"]["targets"]["path"]))
    selected = ([r for r in targets if r["target_id"] == manifest["smoke_target_id"]]
                if role == "smoke" else targets[shard::NUM_SHARDS])
    config = document["run_config"]
    require("Runner summary schema", document["schema"], RUNNER_SCHEMA)
    claim = SMOKE_CLAIM if role == "smoke" else CLAIM
    require("Runner claim", document["claim_policy"], claim)
    checks = {**manifest["configuration"], "claim_policy": claim,
              "num_shards": 1 if role == "smoke" else NUM_SHARDS,
              "shard_index": 0 if role == "smoke" else shard,
              "max_targets": len(selected), "selected_target_ids": [r["target_id"] for r in selected],
              "cache_namespace": manifest["namespaces"]["filtered"],
              "manifest_fingerprint": manifest["assets"]["model_manifest"]["fingerprint"],
              "software": {name: manifest["software"][name]["sha256"] for name in CORE_HASHES}}
    for name in ("targets", "stock", "model_manifest"):
        checks[f"{name}_sha256"] = manifest["assets"][name]["sha256"]
    for name, expected in checks.items():
        require(f"Shard {shard} config {name}", config.get(name), expected)
    require("Runner fingerprint", config["run_fingerprint"], stable_hash({k: v for k, v in config.items() if k != "run_fingerprint"}))
    paths = run_paths(manifest_path, manifest, shard, role)
    legacy = config["legacy_raw_cache"]
    require("Legacy cache mapping", Path(legacy["path"]), paths["legacy_cache"])
    require("Legacy cache namespace", legacy["namespace"], manifest["namespaces"]["legacy"])
    require("Raw reuse scope", legacy["reuse_scope"], "raw_branch_candidates_only")
    require("Legacy actions never reused", legacy["legacy_actions_reused"], False)
    require("Completed count", document["counts"]["completed"], len(selected))
    rows = document["targets"]
    require("Ordered target coverage", [r["target_id"] for r in rows], [r["target_id"] for r in selected])
    for target, row in zip(selected, rows):
        if type(row["success"]) is not bool:
            raise RuntimeError("Success must be a boolean")
        requests = row["expansion_requests"]
        if type(requests) is not int or not 0 <= requests <= 100:
            raise RuntimeError("Logical request budget violated")
        if not math.isfinite(row["elapsed_seconds"]) or row["elapsed_seconds"] < 0:
            raise RuntimeError("Invalid elapsed time")
        record_path = paths["output"] / "targets" / f"{row['target_id']}.json"
        record = read_json(record_path)
        require("Target record schema", record["schema"], "dgta-phase36-integrity-weighted-astar-target-v1")
        require("Target record claim", record["claim_policy"], claim)
        require("Target fingerprint", record["run_fingerprint"], config["run_fingerprint"])
        require("Target identity", record["target"]["target_id"], row["target_id"])
        require("Target product", record["target"]["product_smiles"], target["product_smiles"])
        result = record["result"]
        for key in ("success", "termination", "integrity_filter_metrics"):
            require(f"Raw/summary {key}", result[key], row[key])
        require("Raw requests", result["metrics"]["expansion_requests"], requests)
        require("Raw elapsed", result["metrics"]["elapsed_seconds"], row["elapsed_seconds"])
        metrics = row["integrity_filter_metrics"]
        if any(type(metrics.get(k)) is not int or metrics[k] < 0 for k in
               ("filtered_cache_hits", "legacy_raw_cache_hits", "raw_branch_candidates", "rejected_branch_candidates")):
            raise RuntimeError("Invalid integrity metrics")
        if metrics["rejected_branch_candidates"] > metrics["raw_branch_candidates"]:
            raise RuntimeError("Rejected candidates exceed checked candidates")
        if row["success"]:
            require("Success termination", row["termination"], "success")
            require("Solved frontier", result["remaining_unsolved"], [])
            require("Reaction count", len(result["route"]), row["reaction_count"])
            require("Raw reaction count", result["route_reactions"], row["reaction_count"])
        elif row["reaction_count"] is not None:
            raise RuntimeError("Failed target has a successful reaction count")
    return rows


def wilson(successes: int, total: int) -> list[float] | None:
    if not total:
        return None
    z = 1.959963984540054
    p = successes / total
    d = 1 + z * z / total
    center = (p + z * z / (2 * total)) / d
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / d
    return [center - margin, center + margin]


def summarize(rows: list[dict]) -> dict:
    successes = [r for r in rows if r["success"]]
    requests = sum(r["logical_requests"] for r in rows)
    elapsed = sum(r["elapsed_seconds"] for r in rows)
    return {"records": len(rows), "heavy_element_conserved_stock_connected_routes": len(successes),
            "success_rate": len(successes) / len(rows) if rows else None,
            "wilson_95ci": wilson(len(successes), len(rows)),
            "logical_requests": {"total": requests, "mean_per_target": requests / len(rows) if rows else None,
                                 "successes_per_1000": 1000 * len(successes) / requests if requests else None},
            "elapsed_seconds": {"summed_target_search_seconds": elapsed, "mean_per_target": elapsed / len(rows) if rows else None,
                                "interpretation": "Sum of wall-clock target search durations under concurrent cached execution; not exclusive GPU compute time or a cold-start timing benchmark."},
            "mean_reactions_success": sum(r["reaction_count"] for r in successes) / len(successes) if successes else None,
            "terminations": dict(sorted(Counter(r["termination"] for r in rows).items())),
            "request_budget_curve": {str(b): {"successes": sum(r["success"] and r["logical_requests"] <= b for r in rows),
                                               "success_rate": sum(r["success"] and r["logical_requests"] <= b for r in rows) / len(rows) if rows else None}
                                     for b in (1, 5, 10, 20, 50, 100)},
            "integrity_filter_totals": {k: sum(r["integrity_filter_metrics"][k] for r in rows) for k in
                                        ("filtered_cache_hits", "legacy_raw_cache_hits", "raw_branch_candidates", "rejected_branch_candidates")}}


def combine(manifest_path: Path) -> dict:
    manifest = validate(manifest_path, full_assets=True)
    sources = []
    by_id = {}
    overlap = set(manifest["training_overlap"]["target_ids"])
    for shard in range(NUM_SHARDS):
        path = run_paths(manifest_path, manifest, shard)["output"] / "summary.json"
        document = read_json(path)
        require("Phase-40 execution binding", document["phase40_execution"]["freeze_sha256"], sha(manifest_path))
        rows = check_summary(manifest_path, manifest, document, shard)
        for row in rows:
            target_id = row["target_id"]
            if target_id in by_id:
                raise RuntimeError(f"Duplicate target result: {target_id}")
            by_id[target_id] = {**row, "logical_requests": row["expansion_requests"],
                                "training_product_overlap": target_id in overlap, "shard": shard}
        sources.append({"shard": shard, **receipt(path)})
    ordered = [by_id[r["target_id"]] for r in read_rows(Path(manifest["assets"]["targets"]["path"]))]
    require("Final 1000-target coverage", len(ordered), RECORDS)
    output = {"schema": "dgta-phase40-integrity-chembl1000-stage1-summary-v1", "claim_policy": CLAIM,
              "manifest": receipt(manifest_path), "sources": {"shards": sources},
              "configuration": manifest["configuration"], "training_overlap": manifest["training_overlap"],
              "results": {"all": summarize(ordered),
                          "training_non_overlap": summarize([r for r in ordered if not r["training_product_overlap"]]),
                          "training_overlap": summarize([r for r in ordered if r["training_product_overlap"]])},
              "interpretation": "Frozen zero-retuning single-stage generalization. The atom-source filter is necessary only, not evidence of reaction feasibility. All targets retained; overlap stratum descriptive. Cached concurrent timing cannot establish a speedup.",
              "next_stage": "Freeze this Stage-1 result, then rebuild route-quality and case-study outputs. Any future fallback requires a separate protocol and budget label."}
    atomic_text(manifest_path.parent / "per_target.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered))
    save_json(manifest_path.parent / "summary.json", output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("freeze", "validate", "combine"))
    parser.add_argument("--root", type=Path, default=Path("work/weighted_astar_chembl1000_v1"))
    parser.add_argument("--paroutes-root", type=Path, default=Path("work/weighted_astar_paroutes_n5/full_n5_final_v1"))
    parser.add_argument("--model-manifest", type=Path, default=Path("work/weighted_astar_paroutes_n5/model_manifest_ablation_v1.json"))
    parser.add_argument("--full-assets", action="store_true")
    args = parser.parse_args()
    manifest_path = args.root / "phase40_integrity_v1" / "freeze_manifest.json"
    if args.command == "freeze":
        result = freeze(args.root, args.paroutes_root, args.model_manifest, manifest_path)
    elif args.command == "combine":
        result = combine(manifest_path)
    else:
        validate(manifest_path, full_assets=args.full_assets)
        result = {"status": "PASS", "manifest": receipt(manifest_path)}
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
