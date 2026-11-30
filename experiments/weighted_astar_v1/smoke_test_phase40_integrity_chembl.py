#!/usr/bin/env python3
"""CPU-only synthetic regression for the Phase-40 freeze and result protocol."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import phase40_integrity_chembl_protocol as protocol


def write_rows(path: Path, rows: list[dict]) -> None:
    protocol.atomic_text(path, "".join(json.dumps(r) + "\n" for r in rows))


def must_reject(function, label: str) -> None:
    try:
        function()
    except (RuntimeError, KeyError, FileNotFoundError):
        return
    raise AssertionError(f"Expected rejection: {label}")


def make_fixture(root: Path) -> tuple[Path, Path, Path]:
    chembl = root / "chembl"
    paroutes = root / "paroutes"
    targets = chembl / "targets.jsonl"
    target_rows = [{"target_id": f"chembl-1000-{i:04d}", "source_index": i,
                    "product_smiles": "C" * (i + 2)} for i in range(1000)]
    write_rows(targets, target_rows)
    stock = chembl / "origin_dict.csv"
    protocol.atomic_text(stock, "mol,cost\nC,1\nCC,2\n")
    train = chembl / "train.jsonl"
    write_rows(train, [{"product_smiles": "CC"}])
    model = chembl / "model.json"
    protocol.save_json(model, {"fingerprint": "synthetic-model"})
    ns = protocol.namespaces("synthetic-model")
    assets = {name: protocol.receipt(path) for name, path in
              (("targets", targets), ("stock", stock), ("training_products", train), ("model_manifest", model))}
    assets["model_manifest"]["fingerprint"] = "synthetic-model"
    assets["smoke_target"] = {"target_id": "chembl-1000-0407"}
    old = {"schema": "dgta-phase34-chembl1000-freeze-v1", "assets": assets,
           "training_overlap": {"count": 1, "fraction": 0.001,
                                "target_ids": ["chembl-1000-0007"]}}
    protocol.save_json(chembl / "freeze_manifest.json", old)
    sources = []
    for s in range(4):
        parent = chembl / "full1000" / "stage1" / f"shard_{s}_of_4"
        path = parent / "raw_runner" / "summary.json"
        protocol.save_json(path, {"run_config": {"cache_namespace": ns["legacy"]}})
        (parent / "cache" / ns["legacy"]).mkdir(parents=True)
        sources.append({"shard": s, **protocol.receipt(path)})
    protocol.save_json(chembl / "full1000_summary.json",
                       {"results": {"all": {"records": 1000}}, "sources": {"shards": sources}})
    phase39 = paroutes / "phase39_integrity_fallback_v1"
    write_rows(phase39 / "per_target.jsonl", [{"target_id": f"paroutes-n5-{i:05d}", "success": i < 7486}
                                            for i in range(10000)])
    protocol.save_json(phase39 / "summary.json", {
        "schema": "dgta-phase39-integrity-full-n5-cascade-summary-v1",
        "manifest": {"sha256": protocol.PHASE39_FREEZE_SHA},
        "results": {"records": 10000, "heavy_element_conserved_stock_connected_routes": 7486}})
    manifest_path = chembl / "phase40_integrity_v1" / "freeze_manifest.json"
    # Hash substitutions apply only inside this synthetic test. Production
    # CLI exposes no override or bypass for the pinned source identities.
    with patch.dict(protocol.ASSET_HASHES, {k: v["sha256"] for k, v in assets.items() if k in protocol.ASSET_HASHES}), \
         patch.object(protocol, "OLD_FREEZE_SHA", protocol.sha(chembl / "freeze_manifest.json")), \
         patch.object(protocol, "OLD_SUMMARY_SHA", protocol.sha(chembl / "full1000_summary.json")):
        protocol.freeze(chembl, paroutes, model, manifest_path)
        before = manifest_path.read_bytes()
        protocol.freeze(chembl, paroutes, model, manifest_path)
        assert manifest_path.read_bytes() == before
    return manifest_path, chembl, model


def write_shard(manifest_path: Path, manifest: dict, shard: int) -> dict:
    targets = protocol.read_rows(Path(manifest["assets"]["targets"]["path"]))[shard::12]
    config = {**manifest["configuration"], "claim_policy": protocol.CLAIM,
              "shard_index": shard, "max_targets": len(targets),
              "selected_target_ids": [r["target_id"] for r in targets],
              "cache_namespace": manifest["namespaces"]["filtered"],
              "manifest_fingerprint": manifest["assets"]["model_manifest"]["fingerprint"],
              "software": {n: manifest["software"][n]["sha256"] for n in protocol.CORE_HASHES},
              "legacy_raw_cache": {"path": str(protocol.run_paths(manifest_path, manifest, shard)["legacy_cache"]),
                                   "namespace": manifest["namespaces"]["legacy"],
                                   "reuse_scope": "raw_branch_candidates_only", "legacy_actions_reused": False}}
    for name in ("targets", "stock", "model_manifest"):
        config[f"{name}_sha256"] = manifest["assets"][name]["sha256"]
    config["run_fingerprint"] = protocol.stable_hash(config)
    paths = protocol.run_paths(manifest_path, manifest, shard)
    rows = []
    for target in targets:
        success = target["source_index"] % 3 != 0
        row = {"target_id": target["target_id"], "success": success,
               "termination": "success" if success else "expansion_limit",
               "elapsed_seconds": 1.0, "expansion_requests": 3 if success else 100,
               "reaction_count": 1 if success else None,
               "integrity_filter_metrics": {"filtered_cache_hits": 0, "legacy_raw_cache_hits": 1,
                                            "raw_branch_candidates": 10, "rejected_branch_candidates": 2}}
        result = {"success": success, "termination": row["termination"],
                  "metrics": {"elapsed_seconds": row["elapsed_seconds"], "expansion_requests": row["expansion_requests"]},
                  "route": [{"product": target["product_smiles"], "precursors": [target["product_smiles"] + "Br"]}],
                  "route_reactions": 1, "remaining_unsolved": [] if success else [target["product_smiles"]],
                  "integrity_filter_metrics": row["integrity_filter_metrics"]}
        protocol.save_json(paths["output"] / "targets" / f"{target['target_id']}.json",
                           {"schema": "dgta-phase36-integrity-weighted-astar-target-v1", "claim_policy": protocol.CLAIM,
                            "run_fingerprint": config["run_fingerprint"], "target": target, "result": result})
        rows.append(row)
    summary = {"schema": protocol.RUNNER_SCHEMA, "claim_policy": protocol.CLAIM, "run_config": config,
               "counts": {"completed": len(rows)}, "targets": rows,
               "phase40_execution": {"freeze_sha256": protocol.sha(manifest_path)}}
    protocol.save_json(paths["output"] / "summary.json", summary)
    return summary


def main() -> None:
    here = Path(__file__).resolve().parent
    for name, expected in protocol.CORE_HASHES.items():
        protocol.require(f"Historical core identity: {name}", protocol.sha(here / name), expected)
    checks = ["historical_core_hashes"]
    smoke_parent = here.parents[1] / "tmp"
    smoke_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="phase40-smoke-", dir=smoke_parent) as temporary:
        manifest_path, chembl, model = make_fixture(Path(temporary))
        checks += ["freeze_assets_and_phase39_gate", "idempotent_immutable_freeze"]
        manifest = protocol.validate(manifest_path, full_assets=True)
        assert manifest["namespaces"]["legacy"] != manifest["namespaces"]["filtered"]
        checks.append("separate_integrity_namespace")
        sizes = [len(protocol.read_rows(Path(manifest["assets"]["targets"]["path"]))[s::12]) for s in range(12)]
        assert sizes == [84] * 4 + [83] * 8
        for s in range(12):
            assert protocol.run_paths(manifest_path, manifest, s)["legacy_cache"] == Path(manifest["legacy_raw_cache"]["sources"][s % 4]["cache"])
            write_shard(manifest_path, manifest, s)
        checks += ["twelve_shards_84_83", "nested_legacy_cache_mapping"]
        output = protocol.combine(manifest_path)
        assert output["results"]["all"]["records"] == 1000
        assert output["results"]["all"]["heavy_element_conserved_stock_connected_routes"] == 666
        assert output["results"]["training_non_overlap"]["records"] == 999
        assert output["results"]["training_overlap"]["records"] == 1
        assert len(protocol.read_rows(manifest_path.parent / "per_target.jsonl")) == 1000
        checks += ["complete_1000_target_reconstruction", "predeclared_999_plus_1_strata"]
        path = protocol.run_paths(manifest_path, manifest, 0)["output"] / "summary.json"
        original = protocol.read_json(path)
        for label, mutation in (
            ("incomplete_shard_rejected", lambda d: d["counts"].update(completed=83)),
            ("target_order_rejected", lambda d: d["targets"].reverse()),
            ("legacy_action_reuse_rejected", lambda d: d["run_config"]["legacy_raw_cache"].update(legacy_actions_reused=True)),
            ("wrong_cache_mapping_rejected", lambda d: d["run_config"]["legacy_raw_cache"].update(path="wrong-cache")),
            ("budget_violation_rejected", lambda d: d["targets"][0].update(expansion_requests=101)),
            ("raw_summary_disagreement_rejected", lambda d: d["targets"][1].update(elapsed_seconds=99.0)),
        ):
            tampered = copy.deepcopy(original)
            mutation(tampered)
            if "run_fingerprint" in tampered["run_config"]:
                config = tampered["run_config"]
                config["run_fingerprint"] = protocol.stable_hash({k: v for k, v in config.items() if k != "run_fingerprint"})
            protocol.save_json(path, tampered)
            must_reject(lambda: protocol.combine(manifest_path), label)
            checks.append(label)
        protocol.save_json(path, original)
        raw = protocol.run_paths(manifest_path, manifest, 0)["output"] / "targets" / "chembl-1000-0000.json"
        record = protocol.read_json(raw)
        tampered = copy.deepcopy(record)
        tampered["run_fingerprint"] = "wrong-run"
        protocol.save_json(raw, tampered)
        must_reject(lambda: protocol.combine(manifest_path), "resume_fingerprint_rejected")
        protocol.save_json(raw, record)
        checks.append("resume_fingerprint_rejected")
        mutated = copy.deepcopy(manifest)
        mutated["configuration"]["weight"] = 2.0
        must_reject(lambda: protocol.save_json(manifest_path, mutated, frozen=True), "freeze_overwrite_rejected")
        checks.append("freeze_overwrite_rejected")
        before = model.read_bytes()
        protocol.atomic_text(model, "{}\n")
        must_reject(lambda: protocol.validate(manifest_path), "asset_tampering_rejected")
        model.write_bytes(before)
        checks.append("asset_tampering_rejected")
        smoke = protocol.run_paths(manifest_path, manifest, 0, "smoke")
        formal = protocol.run_paths(manifest_path, manifest, 11)
        assert smoke["cache"] != formal["cache"]
        checks.append("engineering_smoke_cache_isolation")
        protocol.combine(manifest_path)
    print(json.dumps({"status": "PASS", "checks": checks}, indent=2))


if __name__ == "__main__":
    with contextlib.redirect_stdout(io.StringIO()) as captured:
        main()
    print(captured.getvalue(), end="")
