#!/usr/bin/env python3
"""Audit exact PaRoutes product overlap with all project development datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from rdkit import Chem, RDLogger


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonicalize(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None or mol.GetNumAtoms() == 0:
        return ""
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def jsonl_rows(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc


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
        if not canonical:
            invalid += 1
            continue
        products.add(canonical)
    return products, {
        "records": records,
        "missing_product": missing,
        "invalid_product": invalid,
        "unique_canonical_products": len(products),
    }


def overlap_report(
    target_rows: list[dict[str, Any]], reference: set[str]
) -> dict[str, Any]:
    overlapping = [
        row for row in target_rows if row["canonical_product"] in reference
    ]
    return {
        "records": len(target_rows),
        "overlap_records": len(overlapping),
        "overlap_fraction": len(overlapping) / len(target_rows) if target_rows else 0.0,
        "examples": [
            {
                "target_id": row["target_id"],
                "source_index": row["source_index"],
                "product_smiles": row["canonical_product"],
            }
            for row in overlapping[:20]
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--dev-targets", type=Path, required=True)
    parser.add_argument("--closed-input-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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
    for path in [args.targets, args.dev_targets, *reference_paths.values()]:
        if not path.is_file():
            raise FileNotFoundError(path)

    target_rows = []
    for source_index, line in enumerate(
        args.targets.read_text(encoding="utf-8-sig").splitlines()
    ):
        smiles = line.strip()
        if not smiles:
            continue
        canonical = canonicalize(smiles)
        if not canonical:
            raise ValueError(f"Invalid PaRoutes target at source index {source_index}")
        target_rows.append(
            {
                "target_id": f"paroutes-n5-{source_index:05d}",
                "source_index": source_index,
                "canonical_product": canonical,
            }
        )
    target_by_id = {row["target_id"]: row for row in target_rows}
    dev_rows = []
    for row in jsonl_rows(args.dev_targets):
        target_id = str(row["target_id"])
        if target_id not in target_by_id:
            raise RuntimeError(f"Development target is absent from source: {target_id}")
        dev_rows.append(target_by_id[target_id])

    references: dict[str, set[str]] = {}
    reference_reports = {}
    for name, path in reference_paths.items():
        products, counts = load_reference_products(path)
        references[name] = products
        reference_reports[name] = {
            "path": str(path),
            "sha256": sha256_file(path),
            **counts,
        }
    closed_union = set().union(
        *(references[f"closed_{split}"] for split in ("train", "validation", "test"))
    )
    candidate_union = set().union(
        *(
            references[f"candidate_{split}"]
            for split in ("train", "validation", "test")
        )
    )
    all_development_union = closed_union | candidate_union
    comparison_sets = {
        **references,
        "closed_all": closed_union,
        "candidate_all": candidate_union,
        "all_project_data": all_development_union,
    }
    result = {
        "schema": "dgta-paroutes-training-overlap-audit-v1",
        "purpose": (
            "Exact canonical product overlap audit only; no search outcome, route, "
            "label, or reference synthesis is read"
        ),
        "paroutes": {
            "targets": {
                "path": str(args.targets),
                "sha256": sha256_file(args.targets),
                "records": len(target_rows),
            },
            "development_subset": {
                "path": str(args.dev_targets),
                "sha256": sha256_file(args.dev_targets),
                "records": len(dev_rows),
            },
        },
        "references": reference_reports,
        "overlap": {
            name: {
                "all_targets": overlap_report(target_rows, products),
                "development_50": overlap_report(dev_rows, products),
            }
            for name, products in comparison_sets.items()
        },
        "interpretation": {
            "closed_train_overlap": (
                "Nonzero overlap means some benchmark products were present in model "
                "training and must be reported or excluded for an unseen-target claim."
            ),
            "other_project_overlap": (
                "Validation, test, or candidate overlap can contaminate model/rule "
                "selection even when those records were not used for gradient updates."
            ),
            "scope": (
                "This audit detects exact canonical product identity only; it does not "
                "establish route-level or scaffold-level independence."
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
