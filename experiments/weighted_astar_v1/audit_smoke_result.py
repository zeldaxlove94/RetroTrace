#!/usr/bin/env python
"""Offline labelled diagnosis for one development-only Weighted A* smoke run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from single_step_expander import canonical_molecule, canonical_precursors


def cache_path(cache_dir: Path, namespace: str, product: str) -> Path:
    digest = hashlib.sha256(product.encode()).hexdigest()
    return cache_dir / namespace / digest[:2] / f"{digest}.json"


def source_row(path: Path, target_id: str) -> dict:
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("reaction_id")) == target_id:
                return row
    raise KeyError(f"Target {target_id} not found in {path}")


def target_precursors(row: dict) -> str:
    values = row.get("reactant_smiles")
    if not isinstance(values, list):
        return ""
    return canonical_precursors(
        ".".join(
            part
            for value in values
            for part in str(value).split(".")
            if part
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--stock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    result = json.loads(args.result.read_text(encoding="utf-8"))
    target_id = str(result["target_id"])
    product = canonical_molecule(result["target"])
    row = source_row(args.source, target_id)
    truth = target_precursors(row)
    if not truth:
        raise RuntimeError(f"Ground-truth precursors are invalid for {target_id}")
    path = cache_path(args.cache_dir, result["cache_namespace"], product)
    expansion = json.loads(path.read_text(encoding="utf-8"))

    stock = set()
    with args.stock.open(encoding="utf-8") as stream:
        for line in stream:
            canonical = canonical_molecule(line.strip())
            if canonical:
                stock.add(canonical)

    truth_components = truth.split(".")
    action_rows = []
    for action in expansion.get("actions", []):
        precursors = action["precursors"]
        action_rows.append(
            {
                "rank": action["rank"],
                "canonical_precursors": action["canonical_precursors"],
                "sources": action["sources"],
                "ground_truth_exact": action["canonical_precursors"] == truth,
                "components": len(precursors),
                "components_in_stock": sum(value in stock for value in precursors),
                "all_components_in_stock": all(value in stock for value in precursors),
                "policy_probability": action["policy_probability"],
                "search_cost": action["search_cost"],
            }
        )

    truth_all_stock = all(value in stock for value in truth_components)
    exact = [item for item in action_rows if item["ground_truth_exact"]]
    all_stock = [item for item in action_rows if item["all_components_in_stock"]]
    if exact and not truth_all_stock:
        diagnosis = "ground_truth_candidate_present_but_stock_incomplete"
    elif exact:
        diagnosis = "ground_truth_candidate_present_but_search_failed"
    elif all_stock:
        diagnosis = "alternative_all_stock_candidate_present_search_issue"
    else:
        diagnosis = "root_candidate_generation_miss"
    audit = {
        "purpose": "development-only labelled diagnosis; never used by the expander",
        "target_id": target_id,
        "product": product,
        "ground_truth_precursors": truth,
        "ground_truth_components": truth_components,
        "ground_truth_components_in_stock": [
            {"smiles": value, "in_stock": value in stock}
            for value in truth_components
        ],
        "ground_truth_all_in_stock": truth_all_stock,
        "candidate_count": len(action_rows),
        "ground_truth_candidate_present": bool(exact),
        "ground_truth_candidate_rank": exact[0]["rank"] if exact else None,
        "all_stock_candidate_count": len(all_stock),
        "diagnosis": diagnosis,
        "actions": action_rows,
        "claim_policy": "CONTROL_FLOW_SMOKE_ONLY",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
