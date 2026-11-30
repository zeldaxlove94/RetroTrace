#!/usr/bin/env python
"""Run one label-free DGTA Weighted A* route search."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from single_step_expander import SingleStepExpander
from weighted_astar import WeightedAStar, load_stock


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    target_group = parser.add_mutually_exclusive_group(required=True)
    target_group.add_argument("--target")
    target_group.add_argument("--target-file", type=Path)
    parser.add_argument("--target-id", default="smoke-target")
    parser.add_argument("--stock", type=Path, required=True)
    parser.add_argument("--stock-policy", choices=("smoke_only", "benchmark"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--weight", type=float, default=1.5)
    parser.add_argument("--heuristic", choices=("zero", "complexity"), default="complexity")
    parser.add_argument("--step-penalty", type=float, default=0.0)
    parser.add_argument("--max-expansions", type=int, default=100)
    parser.add_argument("--max-expansion-requests", type=int, default=100)
    parser.add_argument(
        "--max-model-calls", type=int, default=None, help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--max-depth", type=int, default=0, help="0 disables the depth limit"
    )
    parser.add_argument("--time-limit-seconds", type=float, default=300.0)
    parser.add_argument("--atom-threshold", type=float, default=0.85)
    parser.add_argument("--candidates-per-branch", type=int, default=5)
    parser.add_argument("--num-beams", type=int, default=5)
    parser.add_argument("--max-input-length", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--branch-mode", choices=("dual", "product", "edit"), default="dual"
    )
    parser.add_argument(
        "--probability-mode",
        choices=("global_softmax", "branch_balanced", "branch_conditional_max"),
        default="global_softmax",
    )
    parser.add_argument(
        "--ranking-mode",
        choices=("learned_reranker", "generator_score"),
        default="learned_reranker",
    )
    args = parser.parse_args()
    if args.max_model_calls is not None:
        if args.max_expansion_requests != 100:
            parser.error("use only one of --max-expansion-requests/--max-model-calls")
        args.max_expansion_requests = args.max_model_calls

    target = args.target
    target_id = args.target_id
    if args.target_file is not None:
        target_row = json.loads(args.target_file.read_text(encoding="utf-8"))
        target = target_row.get("product_smiles")
        target_id = str(target_row.get("target_id", target_id))
        if not target:
            parser.error("--target-file must contain product_smiles")

    stock, stock_audit = load_stock(args.stock)
    stock_audit.update(
        {
            "sha256": sha256(args.stock),
            "policy": args.stock_policy,
            "reporting_allowed": args.stock_policy == "benchmark",
        }
    )
    expander = SingleStepExpander(
        manifest_path=args.manifest,
        cache_dir=args.cache_dir,
        device=args.device,
        atom_threshold=args.atom_threshold,
        candidates_per_branch=args.candidates_per_branch,
        num_beams=args.num_beams,
        max_input_length=args.max_input_length,
        max_new_tokens=args.max_new_tokens,
        branch_mode=args.branch_mode,
        probability_mode=args.probability_mode,
        ranking_mode=args.ranking_mode,
    )
    searcher = WeightedAStar(
        expand=expander.expand,
        stock=stock,
        weight=args.weight,
        step_penalty=args.step_penalty,
        max_expansions=args.max_expansions,
        max_expansion_requests=args.max_expansion_requests,
        max_depth=args.max_depth or None,
        time_limit_seconds=args.time_limit_seconds,
        heuristic=args.heuristic,
    )
    result = searcher.search(target)
    result.update(
        {
            "schema": "dgta-weighted-astar-result-v2",
            "target_id": target_id,
            "stock": stock_audit,
            "manifest": {
                "path": str(args.manifest),
                "fingerprint": expander.manifest["fingerprint"],
            },
            "cache_namespace": expander.namespace,
            "claim_policy": (
                "CONTROL_FLOW_SMOKE_ONLY"
                if args.stock_policy == "smoke_only"
                else "BENCHMARK_RESULT"
            ),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
