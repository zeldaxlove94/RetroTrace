#!/usr/bin/env python3
"""CPU regressions for branch isolation, integrity, freeze and paired analysis."""

import ast
import copy
import hashlib
import importlib
import json
import math
import os
import sys
import tempfile
import types
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import phase41_branch_ablation_protocol as protocol

HERE = Path(__file__).resolve().parent


def must_reject(function):
    try:
        function()
    except (RuntimeError, KeyError, FileNotFoundError):
        return
    raise AssertionError("Expected rejection")


def real_expander_cpu_checks(root):
    # Execute the actual production parsing/cache/prompt/ranking methods with
    # only model loading and neural generation replaced by tiny CPU fixtures.
    # This tests real filtering/probability/cache wiring without CUDA or weights.
    import torch
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from ranking_policies import generator_branch_balanced_probabilities

    module = types.ModuleType("single_step_expander")
    module.__dict__.update(torch=torch, Chem=Chem, Descriptors=Descriptors, math=math,
                           json=json, os=os, tempfile=tempfile, Path=Path, hashlib=hashlib,
                           generator_branch_balanced_probabilities=generator_branch_balanced_probabilities,
                           SYSTEM_PROMPT="test")
    def load_functions(path, names):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), module.__dict__)
    load_functions(HERE.parents[1] / "experiments/reranker_v1/build_reranker_features.py",
                   {"finite", "mol_features", "branch_features"})
    load_functions(HERE.parents[1] / "prepare_dgta_retro_v2_sft.py", {"product_prompt", "edit_prompt"})
    single_source = HERE / "single_step_expander.py"
    load_functions(single_source, {"canonical_molecule", "canonical_precursors", "mapped_product", "stable_hash", "atomic_json", "ExpansionCache"})
    tree = ast.parse(single_source.read_text(encoding="utf-8"))
    original_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SingleStepExpander")
    isolated = copy.deepcopy(original_class)
    isolated.body = [n for n in isolated.body if isinstance(n, ast.FunctionDef) and n.name in {"_prompt", "_rerank", "expand"}]
    exec(compile(ast.Module(body=[isolated], type_ignores=[]), str(single_source), "exec"), module.__dict__)
    base = module.SingleStepExpander
    def initialize(self, manifest_path, cache_dir, **kwargs):
        self.branch_mode = kwargs["branch_mode"]
        self.ranking_mode = "generator_score"
        self.probability_mode = "branch_balanced"
        self.feature_names = None
        self.manifest = {"fingerprint": "cpu-test"}
        self.generation_config = {**copy.deepcopy(protocol.shared.GENERATION),
                                  "branch_mode": self.branch_mode, "num_beams": 10,
                                  "candidates_per_branch": 10, "branch_prior": {self.branch_mode: 1.0}}
        self.namespace = module.stable_hash({"manifest_fingerprint": "cpu-test", "generation": self.generation_config})
        self.cache = module.ExpansionCache(cache_dir, self.namespace)
        self.cache_hits = self.model_calls = self.genuine_dgta_calls = 0
    def dgta(self, canonical, mapped):
        self.genuine_dgta_calls += 1
        return {"predicted_actions": ["DELETE_BOND atoms=1,2"], "predicted_center_atom_maps": [1, 2],
                "confidence_features": {"test_confidence": 0.9}, "predicted_edit_count": 1}
    def generate(self, canonical, mapped, prediction, branch):
        return [{"canonical": value, "rank": i + 1, "valid": bool(value), "sequence_score": -float(i),
                 "sum_logprob": -float(i), "mean_logprob": -float(i), "output_tokens": 3}
                for i, value in enumerate(["CCCBr", "CCCO", "CC", "", "CCCBr", "CCCN", "CCCO", "CCCBr", "CCCN", "CCCO"])]
    base.__init__ = initialize
    base._dgta_prediction = dgta
    base._generate_branch = generate
    with patch.dict(sys.modules, {"single_step_expander": module}):
        sys.modules.pop("integrity_expander", None)
        sys.modules.pop("phase41_branch_expander", None)
        cls = importlib.import_module("phase41_branch_expander").Phase41BranchExpander
        product = cls(manifest_path=root / "unused", cache_dir=root / "product", legacy_cache_dir=root / "disabled", branch_mode="product")
        result = product.expand("CCC")
        assert product.genuine_dgta_calls == 0
        assert result["dgta"]["confidence_features"] == {}
        assert result["branch_candidates"]["edit"] == []
        assert len(result["branch_candidates"]["product"]) == 10
        assert result["cache_provenance"]["legacy_actions_reused"] is False
        assert product.legacy_raw_cache_hits == 0
        assert all(a["canonical_precursors"] not in {"CC", ""} for a in result["actions"])
        assert math.isclose(sum(a["policy_probability"] for a in result["actions"]), 1.0, abs_tol=1e-6)
        assert all(a["active_branch_weights"] == {"product": 1.0} for a in result["actions"])
        before = product.candidate_metrics()
        product.expand("CCC")
        assert product.filtered_cache_hits == 1 and product.candidate_metrics()["generated_sequences_considered"] == 20
        assert product.candidate_metrics()["dgta_forward_calls"] == before["dgta_forward_calls"] == 0
        candidates = result["branch_candidates"]["product"]
        a = product._rerank("CCC", {"signal": 0}, [], candidates)
        b = product._rerank("CCC", {"signal": 10000}, [], candidates)
        assert a == b
        product.tokenizer = types.SimpleNamespace(apply_chat_template=lambda messages, **kwargs: json.dumps(messages))
        assert product._prompt("CCC", "[CH3:1][CH2:2][CH3:3]", dgta(product, "CCC", "unused"), "product") == product._prompt("CCC", "[CH3:1][CH2:2][CH3:3]", {"predicted_actions": [], "predicted_center_atom_maps": []}, "product")
        edit = cls(manifest_path=root / "unused", cache_dir=root / "edit", legacy_cache_dir=root / "disabled", branch_mode="edit")
        edit_result = edit.expand("CCC")
        assert edit.genuine_dgta_calls == 1 and edit.candidate_metrics()["dgta_forward_calls"] == 1
        assert len(edit_result["branch_candidates"]["edit"]) == 10
        assert edit_result["branch_candidates"]["product"] == []
        assert product.namespace != edit.namespace
    sys.modules.pop("integrity_expander", None)
    sys.modules.pop("phase41_branch_expander", None)


def make_fixture(root):
    base = root / "base"
    targets = base / "targets.jsonl"
    target_rows = [{"target_id": f"synthetic-{i:04d}", "product_smiles": "CCC", "source_index": i} for i in range(500)]
    protocol.shared.atomic_text(targets, "".join(json.dumps(r) + "\n" for r in target_rows))
    stock = root / "stock.txt"
    protocol.shared.atomic_text(stock, "C\nCC\n")
    model = root / "model.json"
    protocol.save_json(model, {"fingerprint": "fixture"})
    phase40 = root / "phase40.json"
    protocol.save_json(phase40, {"results": {"all": {"records": 1000}}})
    rows = []
    sources = []
    for i, target in enumerate(target_rows):
        success = i < 296
        rows.append({"target_id": target["target_id"], "success": success,
                     "termination": "success" if success else "expansion_limit", "elapsed_seconds": 1.0,
                     "expansion_requests": 52 if i < 69 else 51, "reaction_count": 1 if success else None,
                     "integrity_filter_metrics": {"filtered_cache_hits": 0, "legacy_raw_cache_hits": 0,
                                                  "raw_branch_candidates": 10, "rejected_branch_candidates": 2}})
        raw = base / "reference" / f"shard_{i % 6}" / "targets" / f"{target['target_id']}.json"
        protocol.save_json(raw, {"target": target, "result": {"success": success, "metrics": {"expansion_requests": rows[-1]["expansion_requests"]}}})
    for s in range(6):
        path = base / "reference" / f"shard_{s}" / "summary.json"
        protocol.save_json(path, {"fixture": s})
        sources.append(protocol.receipt(path))
    reference = base / "phase36_integrity_v1_6shards" / "weighted_astar" / "summary.json"
    protocol.save_json(reference, {"schema": "dgta-phase36-integrity-confirmatory500-combined-v1",
                                  "targets": rows, "configuration": protocol.COMMON, "sources": {"shards": sources}})
    with patch.object(protocol, "TARGET_SHA", protocol.sha(targets)), patch.object(protocol, "STOCK_SHA", protocol.sha(stock)), \
         patch.object(protocol, "REFERENCE_SHA", protocol.sha(reference)), patch.object(protocol, "PHASE40_SHA", protocol.sha(phase40)), \
         patch.dict(protocol.shared.ASSET_HASHES, {"model_manifest": protocol.sha(model)}):
        manifest = protocol.freeze(base, stock, model, phase40)
        protocol.freeze(base, stock, model, phase40)
    return base / "phase41_branch_ablation_v1" / "freeze_manifest.json", manifest, target_rows


def write_shard(path, manifest, targets, arm, shard):
    config = protocol.run_config(path, manifest, arm, shard, "full")
    selected = targets[shard::6]
    records = []
    for target in selected:
        i = target["source_index"]
        success = i < (280 if arm == "product" else 250)
        requests = 2 if success else 100
        record = {"schema": "dgta-phase41-branch-target-v1", "target": target,
                  "run_fingerprint": config["run_fingerprint"], "result": {
                      "success": success, "termination": "success" if success else "expansion_limit",
                      "route_reactions": 1, "route": [{}], "remaining_unsolved": [] if success else ["CCC"],
                      "metrics": {"expansion_requests": requests, "elapsed_seconds": 1.0},
                      "candidate_metrics": {"dgta_forward_calls": 0 if arm == "product" else requests,
                                            "expansion_appearances": requests, "generated_sequences_considered": requests * 10,
                                            "valid_sequences_considered": requests * 9,
                                            "unique_valid_precursors_considered": requests * 8,
                                            "accepted_unique_actions_considered": requests * 7},
                      "integrity_filter_metrics": {"filtered_cache_hits": 0, "legacy_raw_cache_hits": 0,
                                                   "raw_branch_candidates": 10, "rejected_branch_candidates": 2}}}
        raw = protocol.paths(path, arm, shard)["output"] / "targets" / f"{target['target_id']}.json"
        protocol.save_json(raw, record)
        from run_phase41_branch_ablation import summarized_record
        records.append(summarized_record(record))
    protocol.save_json(protocol.paths(path, arm, shard)["output"] / "summary.json",
                       {"schema": "dgta-phase41-branch-shard-summary-v1", "run_config": config,
                        "counts": {"completed": len(records)}, "targets": records})


def main():
    checks = []
    for name, expected in protocol.CORE_HASHES.items():
        protocol.require("Core identity", protocol.sha(HERE / name), expected)
    checks.append("historical_core_identity")
    parent = HERE.parents[1] / "tmp"
    parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="phase41-test-", dir=parent) as temporary:
        root = Path(temporary)
        real_expander_cpu_checks(root / "expander")
        checks += ["product_dgta_inference_bypassed", "product_confidence_scoring_invariant",
                   "product_prompt_edit_invariant", "edit_dgta_conditioning_retained", "true_ten_sequence_generation",
                   "inactive_branch_absent", "integrity_filter_before_scoring", "single_branch_probability_sum",
                   "new_cache_namespace_isolation", "cache_hit_metrics", "legacy_actions_not_reused"]
        path, manifest, targets = make_fixture(root / "protocol")
        checks += ["fixed_reference_identity_and_source_order", "immutable_idempotent_freeze"]
        for arm in protocol.ARMS:
            for shard in range(6):
                write_shard(path, manifest, targets, arm, shard)
        output = protocol.combine(path)
        assert output["methods"]["dual"]["successes"] == 296
        assert output["methods"]["product"]["successes"] == 280
        assert output["methods"]["edit"]["successes"] == 250
        assert output["methods"]["dual"]["candidate_totals"] is None
        assert len(protocol.read_rows(path.parent / "per_target.jsonl")) == 500
        checks += ["six_shard_500_target_reconstruction", "unavailable_dual_candidate_metrics_not_zero"]
        assert protocol.holm({"a": 0.02, "b": 0.03}) == {"a": 0.04, "b": 0.04}
        assert protocol.pairwise(output_rows := [{"target_id": "x", "success": True, "expansion_requests": 1}], output_rows)["exact_mcnemar_p"] == 1.0
        checks += ["two_test_holm_correction", "zero_discordant_exact_mcnemar"]
        summary_path = protocol.paths(path, "product", 0)["output"] / "summary.json"
        original = protocol.read_json(summary_path)
        for label, mutate in (
            ("incomplete_shard_rejected", lambda d: d["counts"].update(completed=0)),
            ("wrong_order_rejected", lambda d: d["targets"].reverse()),
            ("request_overshoot_rejected", lambda d: d["targets"][0].update(expansion_requests=101)),
            ("summary_raw_disagreement_rejected", lambda d: d["targets"][0].update(elapsed_seconds=10)),
        ):
            corrupted = copy.deepcopy(original)
            mutate(corrupted)
            protocol.save_json(summary_path, corrupted)
            must_reject(lambda: protocol.combine(path))
            checks.append(label)
        protocol.save_json(summary_path, original)
        corrupted = copy.deepcopy(manifest)
        corrupted["arms"]["product"]["generation"]["num_beams"] = 5
        protocol.save_json(path, corrupted)
        must_reject(lambda: protocol.validate(path))
        protocol.save_json(path, manifest)
        checks.append("beam5_cache_substitution_rejected")
        protocol.combine(path)
    print(json.dumps({"status": "PASS", "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
