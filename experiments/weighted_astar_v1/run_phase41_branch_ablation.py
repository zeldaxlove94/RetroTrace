#!/usr/bin/env python3
"""Resumable frozen Phase-41 search; model dependencies load after preflight."""

import argparse
import gc
import json
import random
from pathlib import Path

import phase41_branch_ablation_protocol as protocol


def summarized_record(record):
    result = record["result"]
    return {"target_id": record["target"]["target_id"], "success": result["success"],
            "termination": result["termination"], "elapsed_seconds": result["metrics"]["elapsed_seconds"],
            "expansion_requests": result["metrics"]["expansion_requests"],
            "reaction_count": result["route_reactions"] if result["success"] else None,
            "integrity_filter_metrics": result["integrity_filter_metrics"],
            "candidate_metrics": result["candidate_metrics"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--arm", choices=protocol.ARMS, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--role", choices=("full", "smoke"), default="full")
    args = parser.parse_args()
    manifest = protocol.validate(args.manifest)
    config = protocol.run_config(args.manifest, manifest, args.arm, args.shard, args.role)
    locations = protocol.paths(args.manifest, args.arm, args.shard, args.role)
    all_rows = protocol.read_rows(Path(manifest["assets"]["targets"]["path"]))
    target_rows = all_rows[:1] if args.role == "smoke" else all_rows[args.shard::6]

    import numpy as np
    import torch
    from phase41_branch_expander import Phase41BranchExpander
    from single_step_expander import canonical_molecule
    from weighted_astar import WeightedAStar, load_stock

    stock, _ = load_stock(Path(manifest["assets"]["stock"]["path"]))
    expander = Phase41BranchExpander(
        manifest_path=Path(manifest["assets"]["model_manifest"]["path"]),
        cache_dir=locations["cache"], legacy_cache_dir=locations["disabled_legacy"], device="cuda:0",
        atom_threshold=0.85, candidates_per_branch=10, num_beams=10,
        max_input_length=1024, max_new_tokens=256, branch_mode=args.arm,
        probability_mode="branch_balanced", ranking_mode="generator_score")
    protocol.require("Actual cache namespace", expander.namespace, config["cache_namespace"])
    protocol.require("Actual generation policy", expander.generation_config, config["generation"])
    records = []

    def save_summary():
        rows = [summarized_record(record) for record in records]
        doc = {"schema": "dgta-phase41-branch-shard-summary-v1", "claim_policy": protocol.CLAIM,
               "run_config": config, "counts": {"completed": len(rows)}, "targets": rows}
        protocol.save_json(locations["output"] / "summary.json", doc)

    for position, target in enumerate(target_rows, 1):
        target_path = locations["output"] / "targets" / f"{target['target_id']}.json"
        if target_path.exists():
            previous = protocol.read_json(target_path)
            protocol.require("Existing record fingerprint", previous["run_fingerprint"], config["run_fingerprint"])
            protocol.require("Existing target identity", previous["target"], target)
            records.append(previous)
            print(f"resumed={position}/{len(target_rows)} arm={args.arm} target={target['target_id']}", flush=True)
            continue
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        canonical = canonical_molecule(target["product_smiles"])
        if not canonical:
            raise ValueError(f"Invalid target: {target['target_id']}")
        before = expander.integrity_metrics()
        candidates_before = expander.candidate_metrics()
        search = WeightedAStar(expand=expander.expand, stock=stock, weight=1.5,
                               step_penalty=0.0, max_expansions=100, max_expansion_requests=100,
                               max_depth=None, time_limit_seconds=300.0, heuristic="complexity")
        result = search.search(canonical)
        after = expander.integrity_metrics()
        result["integrity_filter_metrics"] = {k: after[k] - before[k] for k in before}
        candidates_after = expander.candidate_metrics()
        result["candidate_metrics"] = {k: candidates_after[k] - candidates_before[k] for k in candidates_before}
        record = {"schema": "dgta-phase41-branch-target-v1", "claim_policy": protocol.CLAIM,
                  "run_fingerprint": config["run_fingerprint"], "target": target, "result": result}
        protocol.save_json(target_path, record)
        records.append(record)
        save_summary()
        print(f"completed={position}/{len(target_rows)} arm={args.arm} target={target['target_id']} "
              f"success={result['success']} termination={result['termination']} "
              f"requests={result['metrics']['expansion_requests']} "
              f"elapsed={result['metrics']['elapsed_seconds']:.1f}s", flush=True)
        del search
        gc.collect()
        torch.cuda.empty_cache()
    save_summary()
    protocol.validate_rows(args.manifest, manifest, args.arm, args.shard, args.role)
    print(json.dumps({"phase41_runner": "PASS", "arm": args.arm, "role": args.role,
                      "summary": str(locations["output"] / "summary.json")}), flush=True)


if __name__ == "__main__":
    main()
