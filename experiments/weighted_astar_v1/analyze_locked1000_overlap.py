#!/usr/bin/env python3
"""Combine the two frozen PaRoutes-500 comparisons and audit exact overlap.

This is a post-hoc reporting audit. It does not inspect routes, labels, or outcomes
for any PaRoutes target outside the two already evaluated cohorts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

from rdkit import Chem, RDLogger


EXPECTED_SCHEMA = "dgta-paroutes-locked-search-strategy-comparison-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def jsonl_rows(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc


def canonicalize(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None or mol.GetNumAtoms() == 0:
        return ""
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def load_reference_products(path: Path) -> tuple[set[str], dict[str, int]]:
    products: set[str] = set()
    records = 0
    missing = 0
    invalid = 0
    for row in jsonl_rows(path):
        records += 1
        value = row.get("product_smiles")
        if value in (None, ""):
            missing += 1
            continue
        canonical = canonicalize(str(value))
        if canonical:
            products.add(canonical)
        else:
            invalid += 1
    return products, {
        "records": records,
        "missing_product": missing,
        "invalid_product": invalid,
        "unique_canonical_products": len(products),
    }


def wilson(successes: int, records: int) -> dict[str, float]:
    if records == 0:
        return {"low": 0.0, "high": 0.0}
    z = 1.959963984540054
    rate = successes / records
    denominator = 1.0 + z * z / records
    center = (rate + z * z / (2.0 * records)) / denominator
    half = (
        z
        * math.sqrt(
            rate * (1.0 - rate) / records
            + z * z / (4.0 * records * records)
        )
        / denominator
    )
    return {"low": center - half, "high": center + half}


def exact_mcnemar(weighted_only: int, direct_only: int) -> float:
    discordant = weighted_only + direct_only
    if discordant == 0:
        return 1.0
    tail = min(weighted_only, direct_only)
    probability = sum(math.comb(discordant, k) for k in range(tail + 1))
    return min(1.0, 2.0 * probability / (2**discordant))


def paired_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    both = sum(row["weighted_first"] and row["direct_retrostar"] for row in rows)
    weighted_only = sum(
        row["weighted_first"] and not row["direct_retrostar"] for row in rows
    )
    direct_only = sum(
        row["direct_retrostar"] and not row["weighted_first"] for row in rows
    )
    neither = len(rows) - both - weighted_only - direct_only
    weighted_success = both + weighted_only
    direct_success = both + direct_only
    records = len(rows)
    return {
        "records": records,
        "counts": {
            "weighted_first_success": weighted_success,
            "direct_retrostar_success": direct_success,
            "both_success": both,
            "weighted_first_only": weighted_only,
            "direct_retrostar_only": direct_only,
            "neither_success": neither,
        },
        "rates": {
            "weighted_first_success": weighted_success / records if records else 0.0,
            "direct_retrostar_success": direct_success / records if records else 0.0,
            "absolute_difference_weighted_minus_direct": (
                (weighted_success - direct_success) / records if records else 0.0
            ),
        },
        "wilson_95": {
            "weighted_first": wilson(weighted_success, records),
            "direct_retrostar": wilson(direct_success, records),
        },
        "paired_exact_mcnemar_p": exact_mcnemar(weighted_only, direct_only),
    }


def validate_comparison(path: Path, cohort_index: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema") != EXPECTED_SCHEMA:
        raise RuntimeError(f"Unexpected schema in {path}: {document.get('schema')}")
    records = int(document.get("records", -1))
    targets = document.get("targets")
    if records != 500 or not isinstance(targets, list) or len(targets) != records:
        raise RuntimeError(f"Expected exactly 500 target outcomes in {path}")

    normalized = []
    seen: set[str] = set()
    for item in targets:
        target_id = str(item["target_id"])
        if target_id in seen:
            raise RuntimeError(f"Duplicate target in {path}: {target_id}")
        seen.add(target_id)
        weighted = item.get("weighted_first")
        direct = item.get("direct_retrostar")
        if not isinstance(weighted, bool) or not isinstance(direct, bool):
            raise RuntimeError(f"Non-boolean outcome for {target_id} in {path}")
        normalized.append(
            {
                "target_id": target_id,
                "cohort_index": cohort_index,
                "weighted_first": weighted,
                "direct_retrostar": direct,
            }
        )

    calculated = paired_summary(normalized)
    for key in (
        "weighted_first_success",
        "direct_retrostar_success",
        "both_success",
        "weighted_first_only",
        "direct_retrostar_only",
        "neither_success",
    ):
        if int(document["counts"][key]) != calculated["counts"][key]:
            raise RuntimeError(f"Count mismatch for {key} in {path}")
    return document, normalized


def load_paroutes_targets(path: Path) -> dict[str, dict[str, Any]]:
    result = {}
    for source_index, raw_line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines()
    ):
        smiles = raw_line.strip()
        if not smiles:
            continue
        canonical = canonicalize(smiles)
        if not canonical:
            raise RuntimeError(f"Invalid PaRoutes target at source index {source_index}")
        target_id = f"paroutes-n5-{source_index:05d}"
        result[target_id] = {
            "source_index": source_index,
            "product_smiles": canonical,
        }
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison", type=Path, action="append", required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--closed-input-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.comparison) != 2:
        raise RuntimeError("Exactly two frozen 500-target comparisons are required")
    RDLogger.DisableLog("rdApp.error")

    reference_paths = {
        **{
            f"closed_{split}": args.closed_input_dir / f"{split}.model.jsonl"
            for split in ("train", "validation", "test")
        },
        **{
            f"candidate_{split}": args.candidate_dir / f"{split}.jsonl"
            for split in ("train", "validation", "test")
        },
    }
    required_paths = [*args.comparison, args.targets, *reference_paths.values()]
    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    comparison_documents = []
    outcome_rows = []
    cohort_ids = []
    for cohort_index, path in enumerate(args.comparison, 1):
        document, rows = validate_comparison(path, cohort_index)
        comparison_documents.append(document)
        outcome_rows.extend(rows)
        cohort_ids.append({row["target_id"] for row in rows})
    overlap_between_cohorts = sorted(cohort_ids[0] & cohort_ids[1])
    if overlap_between_cohorts:
        raise RuntimeError(
            f"The two frozen cohorts overlap: {overlap_between_cohorts[:5]}"
        )
    if len(outcome_rows) != 1000:
        raise RuntimeError("Expected 1,000 unique evaluated targets")

    target_catalog = load_paroutes_targets(args.targets)
    references = {}
    reference_reports = {}
    for name, path in reference_paths.items():
        products, counts = load_reference_products(path)
        references[name] = products
        reference_reports[name] = {
            "path": str(path),
            "sha256": sha256_file(path),
            **counts,
        }
    closed_train = references["closed_train"]
    all_project_data = set().union(*references.values())

    annotated = []
    for row in outcome_rows:
        target_id = row["target_id"]
        if target_id not in target_catalog:
            raise RuntimeError(f"Comparison target absent from PaRoutes source: {target_id}")
        target = target_catalog[target_id]
        product = target["product_smiles"]
        annotated.append(
            {
                **row,
                "source_index": target["source_index"],
                "product_smiles": product,
                "overlap_closed_train": product in closed_train,
                "overlap_all_project_data": product in all_project_data,
            }
        )

    subsets = {
        "all_1000": annotated,
        "closed_train_unseen": [
            row for row in annotated if not row["overlap_closed_train"]
        ],
        "closed_train_seen": [
            row for row in annotated if row["overlap_closed_train"]
        ],
        "all_project_data_unseen": [
            row for row in annotated if not row["overlap_all_project_data"]
        ],
        "all_project_data_seen": [
            row for row in annotated if row["overlap_all_project_data"]
        ],
    }

    weighted_requests = sum(
        int(document["totals"]["weighted_first"]["search_requests_or_calls"])
        for document in comparison_documents
    )
    direct_requests = sum(
        int(document["totals"]["direct_retrostar"]["search_requests_or_calls"])
        for document in comparison_documents
    )
    result = {
        "schema": "dgta-paroutes-locked1000-overlap-analysis-v1",
        "claim_policy": "POST_HOC_AUDIT_OF_TWO_COMPLETED_LOCKED_500_COHORTS",
        "purpose": (
            "Combine the two frozen paired comparisons and test whether the result "
            "persists after exact canonical product overlap exclusions."
        ),
        "inputs": {
            "comparisons": [
                {
                    "path": str(path),
                    "sha256": sha256_file(path),
                    "records": int(document["records"]),
                    "weighted_first_success": int(
                        document["counts"]["weighted_first_success"]
                    ),
                    "direct_retrostar_success": int(
                        document["counts"]["direct_retrostar_success"]
                    ),
                }
                for path, document in zip(args.comparison, comparison_documents)
            ],
            "paroutes_targets": {
                "path": str(args.targets),
                "sha256": sha256_file(args.targets),
                "records": len(target_catalog),
            },
            "references": reference_reports,
        },
        "validation": {
            "cohort_records": [len(ids) for ids in cohort_ids],
            "cohort_target_overlap": len(overlap_between_cohorts),
            "combined_unique_targets": len({row["target_id"] for row in annotated}),
        },
        "subsets": {
            name: paired_summary(rows) for name, rows in subsets.items()
        },
        "resource_comparison_all_1000": {
            "weighted_first_search_requests_or_calls": weighted_requests,
            "direct_retrostar_search_requests_or_calls": direct_requests,
            "weighted_first_requests_saved": direct_requests - weighted_requests,
            "weighted_first_fraction_saved": (
                (direct_requests - weighted_requests) / direct_requests
                if direct_requests
                else 0.0
            ),
            "scope": (
                "Subset request counts are not reported because the frozen comparison "
                "files contain aggregate, not per-target, request counts."
            ),
        },
        "targets": sorted(annotated, key=lambda row: row["source_index"]),
        "interpretation": {
            "closed_train_unseen": (
                "Excludes exact canonical products used for gradient training."
            ),
            "all_project_data_unseen": (
                "Conservative sensitivity subset excluding exact products in Closed "
                "train/validation/test and candidate train/validation/test."
            ),
            "scope": (
                "Exact-product exclusion does not establish scaffold- or route-level "
                "independence. The two 500-target cohorts were frozen sequential "
                "positions in the parent lock, not a new random sample."
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: result[key] for key in ("schema", "validation", "subsets", "resource_comparison_all_1000")}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
