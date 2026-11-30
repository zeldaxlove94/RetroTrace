#!/usr/bin/env python3
"""Diagnose why one branch mode misses a route found by another mode."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from rdkit import Chem, RDLogger


RDLogger.DisableLog("rdApp.error")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-id", required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--global-summary", type=Path, required=True)
    parser.add_argument("--global-target", type=Path, required=True)
    parser.add_argument("--edit-summary", type=Path, required=True)
    parser.add_argument("--edit-target", type=Path, required=True)
    parser.add_argument("--balanced-summary", type=Path, required=True)
    parser.add_argument("--balanced-target", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_molecule(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None or mol.GetNumAtoms() == 0:
        return ""
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def canonical_precursors(values: list[str]) -> str:
    components = [canonical_molecule(value) for value in values]
    if not components or any(not value for value in components):
        return ""
    return ".".join(sorted(components))


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def cache_path(cache_dir: Path, namespace: str, product: str) -> Path:
    digest = hashlib.sha256(product.encode()).hexdigest()
    return cache_dir / namespace / digest[:2] / f"{digest}.json"


def load_run(name: str, summary_path: Path, target_path: Path) -> dict[str, Any]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    target = json.loads(target_path.read_text(encoding="utf-8"))
    config = summary["run_config"]
    return {
        "name": name,
        "summary_path": str(summary_path),
        "summary_sha256": sha256_file(summary_path),
        "target_path": str(target_path),
        "target_sha256": sha256_file(target_path),
        "namespace": str(config["cache_namespace"]),
        "branch_mode": config.get("branch_mode"),
        "probability_mode": config.get("probability_mode", "global_softmax"),
        "target": target,
    }


def action_view(action: dict[str, Any]) -> dict[str, Any]:
    return {
        "rank": action.get("rank"),
        "canonical_precursors": action.get("canonical_precursors"),
        "sources": action.get("sources", []),
        "reranker_score": action.get("reranker_score"),
        "policy_probability": action.get("policy_probability"),
        "policy_probability_components": action.get(
            "policy_probability_components", {}
        ),
        "search_cost": action.get("search_cost"),
    }


def inspect_expansion(
    run: dict[str, Any], cache_dir: Path, product: str, desired: str
) -> dict[str, Any]:
    path = cache_path(cache_dir, run["namespace"], product)
    if not path.exists():
        return {
            "cache_present": False,
            "reference_action_present": False,
            "cache_path": str(path),
        }
    expansion = json.loads(path.read_text(encoding="utf-8"))
    actions = expansion.get("actions", [])
    matched = next(
        (
            action
            for action in actions
            if action.get("canonical_precursors") == desired
        ),
        None,
    )
    return {
        "cache_present": True,
        "cache_path": str(path),
        "cache_sha256": sha256_file(path),
        "candidate_count": len(actions),
        "reference_action_present": matched is not None,
        "reference_action": action_view(matched) if matched is not None else None,
        "top_actions": [action_view(action) for action in actions[:5]],
    }


def order_route_reactions(
    reactions: list[dict[str, Any]], root_product: str
) -> list[dict[str, Any]]:
    """Return a deterministic root-first traversal of a route reaction set."""
    by_product: dict[str, dict[str, Any]] = {}
    for reaction in reactions:
        product = canonical_molecule(reaction["product"])
        if product:
            by_product[product] = reaction
    ordered: list[dict[str, Any]] = []
    visited: set[str] = set()
    queue = [root_product]
    while queue:
        product = queue.pop(0)
        if product in visited or product not in by_product:
            continue
        visited.add(product)
        reaction = by_product[product]
        ordered.append(reaction)
        queue.extend(
            canonical_molecule(value)
            for value in reaction.get("reactants", [])
        )
    ordered.extend(
        by_product[product]
        for product in sorted(by_product)
        if product not in visited
    )
    return ordered


def main() -> None:
    args = parse_args()
    runs = [
        load_run("global_dual", args.global_summary, args.global_target),
        load_run("edit_only", args.edit_summary, args.edit_target),
        load_run("branch_balanced", args.balanced_summary, args.balanced_target),
    ]
    for run in runs:
        observed = str(run["target"]["target"]["target_id"])
        if observed != args.target_id:
            raise ValueError(
                f"Target mismatch for {run['name']}: {observed} != {args.target_id}"
            )

    reference = runs[1]["target"]["result"].get("first_route")
    if not reference or not reference.get("all_terminal_molecules_in_stock"):
        raise RuntimeError("The Edit-only target does not contain a stock-connected route")

    root_product = canonical_molecule(
        runs[1]["target"]["target"]["product_smiles"]
    )
    route_reactions = order_route_reactions(
        list(reference.get("reactions", [])), root_product
    )
    steps = []
    for index, reaction in enumerate(route_reactions, start=1):
        product = canonical_molecule(reaction["product"])
        desired = canonical_precursors(list(reaction["reactants"]))
        if not product or not desired:
            raise ValueError(f"Invalid reference reaction at step {index}")
        steps.append(
            {
                "reference_step": index,
                "product": product,
                "reference_precursors": desired,
                "modes": {
                    run["name"]: inspect_expansion(
                        run, args.cache_dir, product, desired
                    )
                    for run in runs
                },
            }
        )

    balanced_blocker = None
    for step in steps:
        mode = step["modes"]["branch_balanced"]
        if not mode["cache_present"]:
            balanced_blocker = {
                "reference_step": step["reference_step"],
                "type": "reference_product_not_expanded",
                "interpretation": (
                    "The balanced search did not reach this reference product; inspect "
                    "the preceding step's rank and probability."
                ),
            }
            break
        if not mode["reference_action_present"]:
            balanced_blocker = {
                "reference_step": step["reference_step"],
                "type": "reference_action_not_generated",
                "interpretation": (
                    "The balanced expander reached the product but did not generate the "
                    "Edit-only reference action."
                ),
            }
            break
    if balanced_blocker is None:
        balanced_blocker = {
            "reference_step": None,
            "type": "route_actions_available_but_search_not_completed",
            "interpretation": (
                "All Edit-only route actions were available; the remaining issue is search "
                "ordering or the fixed model-call/time budget."
            ),
        }

    output = {
        "schema": "dgta-branch-route-diagnosis-v1",
        "claim_policy": "PAROUTES_DEVELOPMENT_DIAGNOSIS_ONLY",
        "target_id": args.target_id,
        "reference": {
            "mode": "edit_only",
            "reaction_count": reference.get("reaction_count"),
            "all_terminal_molecules_in_stock": reference.get(
                "all_terminal_molecules_in_stock"
            ),
        },
        "runs": [
            {
                key: value
                for key, value in run.items()
                if key not in {"target"}
            }
            | {
                "success": bool(run["target"]["result"].get("success")),
                "stock_connected": bool(
                    (run["target"]["result"].get("first_route") or {}).get(
                        "all_terminal_molecules_in_stock", False
                    )
                ),
            }
            for run in runs
        ],
        "balanced_first_blocker": balanced_blocker,
        "reference_route_steps": steps,
    }
    atomic_json(args.output, output)
    print(json.dumps(output, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
