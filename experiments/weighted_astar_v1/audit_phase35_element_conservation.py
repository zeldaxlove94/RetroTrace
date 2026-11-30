#!/usr/bin/env python3
"""Audit necessary heavy-element conservation of frozen Stage-1 routes."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
from typing import Any

from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors


SCHEMA = "dgta-phase35-heavy-element-conservation-audit-v1"
SALT = "dgta-bio-case-study-v1"
EXPECTED = {
    "paroutes_summary": "7b4972a20cace2b7195ed5d660401f536567b49933123dd131f4671b6de96b05",
    "paroutes_per_target": "faa402cc62107b2ac65bb2c6d34d219db813e1aea1df58295f51e09b1416d0de",
    "chembl_summary": "717a3abf845bd2b959138000a0e3fb428b34dce00cf1d7b71414b41560c71042",
    "chembl_per_target": "a42213c8863f1430cb672adb40d7bb18cb52921964e5fef2eb4c0c0e305ac412",
    "case_selection": "c76317034b25c4c1ac817f5914747cd1d9b25edf0b3bb6f13076190f034b048b",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_hash(label: str, path: Path) -> dict[str, str]:
    actual = sha256_file(path)
    if actual != EXPECTED[label]:
        raise RuntimeError(
            f"Hash mismatch for {label}: actual={actual}, expected={EXPECTED[label]}"
        )
    return {"path": str(path), "sha256": actual}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def target_path(root: Path, shard: int, target_id: str) -> Path:
    return root / f"shard_{shard}_of_4" / "raw_runner" / "targets" / f"{target_id}.json"


def atom_counts(mol: Chem.Mol) -> collections.Counter[str]:
    return collections.Counter(atom.GetSymbol() for atom in mol.GetAtoms())


def audit_action(action: dict[str, Any]) -> dict[str, Any]:
    product_smiles = str(action.get("product", ""))
    precursor_smiles = [str(value) for value in action.get("precursors", [])]
    product = Chem.MolFromSmiles(product_smiles)
    precursors = [Chem.MolFromSmiles(value) for value in precursor_smiles]
    invalid = []
    if product is None:
        invalid.append({"role": "product", "smiles": product_smiles})
    invalid.extend(
        {"role": "precursor", "smiles": smiles}
        for smiles, mol in zip(precursor_smiles, precursors)
        if mol is None
    )
    if invalid:
        return {
            "step": action.get("step"),
            "passes_heavy_element_conservation": False,
            "invalid_smiles": invalid,
            "deficits": {},
            "sources": list(action.get("sources", [])),
        }

    product_counts = atom_counts(product)
    precursor_counts: collections.Counter[str] = collections.Counter()
    for precursor in precursors:
        precursor_counts.update(atom_counts(precursor))
    deficits = {
        element: int(product_counts[element] - precursor_counts[element])
        for element in sorted(product_counts)
        if element != "H" and product_counts[element] > precursor_counts[element]
    }
    return {
        "step": int(action.get("step", 0)),
        "passes_heavy_element_conservation": not deficits,
        "invalid_smiles": [],
        "deficits": deficits,
        "product_formula": rdMolDescriptors.CalcMolFormula(product),
        "precursor_formulas": [rdMolDescriptors.CalcMolFormula(mol) for mol in precursors],
        "sources": list(action.get("sources", [])),
        "candidate_rank": action.get("candidate_rank"),
        "policy_probability": action.get("policy_probability"),
    }


def audit_route(row: dict[str, Any], root: Path, benchmark: str) -> dict[str, Any]:
    target_id = str(row["target_id"])
    path = target_path(root, int(row["shard"]), target_id)
    record = read_json(path)
    if str(record.get("target", {}).get("target_id")) != target_id:
        raise RuntimeError(f"Target mismatch at {path}")
    result = record.get("result", {})
    if not bool(result.get("success")):
        raise RuntimeError(f"Per-target summary says success but raw route does not: {target_id}")
    route = result.get("route", [])
    action_audits = [audit_action(action) for action in route]
    violating = [action for action in action_audits if not action["passes_heavy_element_conservation"]]
    return {
        "benchmark": benchmark,
        "target_id": target_id,
        "raw_result_path": str(path),
        "raw_result_sha256": sha256_file(path),
        "logical_requests": int(row["logical_requests"]),
        "elapsed_seconds": float(row["elapsed_seconds"]),
        "reaction_count": int(row["reaction_count"]),
        "route_all_steps_heavy_element_conserved": not violating,
        "action_count": len(action_audits),
        "violating_action_count": len(violating),
        "violating_actions": violating,
        "training_product_overlap": row.get("training_product_overlap"),
    }


def source_key(sources: list[str]) -> str:
    value = sorted(set(str(source) for source in sources))
    return "+".join(value) if value else "unclassified"


def summarize(rows: list[dict[str, Any]], total_targets: int) -> dict[str, Any]:
    route_pass = [row for row in rows if row["route_all_steps_heavy_element_conserved"]]
    action_total = sum(row["action_count"] for row in rows)
    violating_total = sum(row["violating_action_count"] for row in rows)
    element_deficits: collections.Counter[str] = collections.Counter()
    source_stats: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    for row in rows:
        for action in row["violating_actions"]:
            element_deficits.update(action["deficits"])
            source_stats[source_key(action["sources"])]["violating"] += 1
        # Recover total action-source counts by rereading only stored violating actions is impossible;
        # source-specific rates are deliberately not reported here.
    return {
        "benchmark_targets": total_targets,
        "runner_stock_connected_routes": len(rows),
        "routes_all_steps_heavy_element_conserved": len(route_pass),
        "fraction_of_runner_successes_passing": len(route_pass) / len(rows) if rows else None,
        "necessary_condition_success_rate_over_all_targets": len(route_pass) / total_targets,
        "routes_with_at_least_one_violation": len(rows) - len(route_pass),
        "actions": {
            "total": action_total,
            "passing": action_total - violating_total,
            "violating": violating_total,
            "passing_fraction": (action_total - violating_total) / action_total if action_total else None,
        },
        "summed_missing_heavy_atoms_by_element": dict(sorted(element_deficits.items())),
        "violating_actions_by_source_pattern": {
            key: value["violating"] for key, value in sorted(source_stats.items())
        },
        "interpretation": (
            "Passing is a necessary atom-source check only and does not establish reaction "
            "feasibility. Failing means the listed precursors cannot supply every heavy atom "
            "present in the product."
        ),
    }


def selection_digest(panel: str, target_id: str) -> str:
    return hashlib.sha256(f"{SALT}|{panel}|{target_id}".encode("utf-8")).hexdigest()


def mixed_profile(route: list[dict[str, Any]]) -> bool:
    source_sets = [set(action.get("sources", [])) for action in route]
    edit_only = any(value == {"edit"} for value in source_sets)
    product_only = any(value == {"product"} for value in source_sets)
    cross = any({"edit", "product"}.issubset(value) for value in source_sets)
    return (edit_only and product_only) or (cross and (edit_only or product_only))


def sensitivity_candidate(
    panel: str,
    rows: list[dict[str, Any]],
    root: Path,
    route_audits: dict[str, dict[str, Any]],
    request_iqr: list[float],
    require_non_overlap: bool,
) -> dict[str, Any] | None:
    candidates = []
    for row in rows:
        target_id = str(row["target_id"])
        audit = route_audits.get(target_id)
        if audit is None or not audit["route_all_steps_heavy_element_conserved"]:
            continue
        if require_non_overlap and bool(row.get("training_product_overlap")):
            continue
        if not (request_iqr[0] <= int(row["logical_requests"]) <= request_iqr[1]):
            continue
        path = target_path(root, int(row["shard"]), target_id)
        result = read_json(path)["result"]
        length = int(result.get("route_reactions", len(result.get("route", []))))
        if not 3 <= length <= 5 or not mixed_profile(result.get("route", [])):
            continue
        candidates.append(
            {
                "target_id": target_id,
                "selection_digest": selection_digest(panel, target_id),
                "logical_requests": int(row["logical_requests"]),
                "reaction_count": length,
                "raw_result_path": str(path),
                "raw_result_sha256": sha256_file(path),
            }
        )
    if not candidates:
        return None
    candidates.sort(key=lambda value: (value["selection_digest"], value["target_id"]))
    return {"eligible_count": len(candidates), "first_passing_candidate": candidates[0]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paroutes-summary", type=Path, required=True)
    parser.add_argument("--paroutes-per-target", type=Path, required=True)
    parser.add_argument("--paroutes-stage1-dir", type=Path, required=True)
    parser.add_argument("--chembl-summary", type=Path, required=True)
    parser.add_argument("--chembl-per-target", type=Path, required=True)
    parser.add_argument("--chembl-stage1-dir", type=Path, required=True)
    parser.add_argument("--case-selection", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    sources = {
        "paroutes_summary": require_hash("paroutes_summary", args.paroutes_summary),
        "paroutes_per_target": require_hash("paroutes_per_target", args.paroutes_per_target),
        "chembl_summary": require_hash("chembl_summary", args.chembl_summary),
        "chembl_per_target": require_hash("chembl_per_target", args.chembl_per_target),
        "case_selection": require_hash("case_selection", args.case_selection),
    }
    case_selection = read_json(args.case_selection)
    paroutes_rows = read_jsonl(args.paroutes_per_target)
    chembl_rows = read_jsonl(args.chembl_per_target)
    paroutes_success = [row for row in paroutes_rows if bool(row["success"])]
    chembl_success = [row for row in chembl_rows if bool(row["success"])]
    if len(paroutes_success) != 8400 or len(chembl_success) != 876:
        raise RuntimeError(
            f"Unexpected success counts: PaRoutes={len(paroutes_success)}, ChEMBL={len(chembl_success)}"
        )

    audited = []
    for index, row in enumerate(paroutes_success, 1):
        audited.append(audit_route(row, args.paroutes_stage1_dir, "PaRoutes n5"))
        if index % 1000 == 0:
            print(f"audited_paroutes={index}/{len(paroutes_success)}", flush=True)
    for index, row in enumerate(chembl_success, 1):
        audited.append(audit_route(row, args.chembl_stage1_dir, "ChEMBL-1000"))
        if index % 200 == 0:
            print(f"audited_chembl={index}/{len(chembl_success)}", flush=True)

    paroutes_audits = [row for row in audited if row["benchmark"] == "PaRoutes n5"]
    chembl_audits = [row for row in audited if row["benchmark"] == "ChEMBL-1000"]
    paroutes_by_id = {row["target_id"]: row for row in paroutes_audits}
    chembl_by_id = {row["target_id"]: row for row in chembl_audits}

    selected = {}
    for panel, lookup in (("A", paroutes_by_id), ("B", chembl_by_id)):
        target_id = str(case_selection["panels"][panel]["selected"]["target_id"])
        selected[panel] = lookup[target_id]

    sensitivity = {
        "A": sensitivity_candidate(
            "A",
            paroutes_success,
            args.paroutes_stage1_dir,
            paroutes_by_id,
            list(case_selection["request_iqr"]["paroutes_success"]),
            False,
        ),
        "B": sensitivity_candidate(
            "B",
            chembl_success,
            args.chembl_stage1_dir,
            chembl_by_id,
            list(case_selection["request_iqr"]["chembl_success"]),
            True,
        ),
    }

    output = {
        "schema": SCHEMA,
        "rdkit_version": rdBase.rdkitVersion,
        "sources": sources,
        "rule": (
            "For every reaction action and every non-hydrogen element, the summed "
            "precursor atom count must be at least the product atom count."
        ),
        "scope": "Frozen Stage-1 runner-reported successful routes only.",
        "results": {
            "paroutes_n5": summarize(paroutes_audits, 10_000),
            "chembl_1000": summarize(chembl_audits, 1_000),
        },
        "selected_positive_cases": selected,
        "first_digest_ordered_sensitivity_candidates_passing_necessary_check": sensitivity,
        "claim_boundary": (
            "This audit detects definite atom-source impossibilities. Passing does not prove "
            "chemical validity, selectivity, conditions, yield, safety, or experimental feasibility."
        ),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "summary.json"
    per_target_path = args.output_dir / "per_target.jsonl"
    atomic_text(summary_path, json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    atomic_text(
        per_target_path,
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in audited),
    )
    receipt = {
        "summary": {"path": str(summary_path), "sha256": sha256_file(summary_path)},
        "per_target": {"path": str(per_target_path), "sha256": sha256_file(per_target_path)},
        "selected_positive_cases_pass": {
            panel: row["route_all_steps_heavy_element_conserved"]
            for panel, row in selected.items()
        },
    }
    print(json.dumps(receipt, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
