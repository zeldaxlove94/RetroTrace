#!/usr/bin/env python3
"""Audit PaRoutes target and stock text files before search experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from rdkit import Chem


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonicalize(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def audit_file(path: Path) -> tuple[dict[str, Any], list[str], set[str]]:
    raw = path.read_bytes()
    lines = raw.decode("utf-8-sig").splitlines()
    records = [line.strip() for line in lines if line.strip()]

    valid_canonical: list[str] = []
    invalid: list[dict[str, Any]] = []
    for index, smiles in enumerate(records, start=1):
        canonical = canonicalize(smiles)
        if canonical is None:
            invalid.append({"record_index": index, "smiles": smiles})
        else:
            valid_canonical.append(canonical)

    unique_raw = set(records)
    unique_canonical = set(valid_canonical)
    report = {
        "path": str(path),
        "sha256": sha256_file(path),
        "bytes": len(raw),
        "physical_lines": len(lines),
        "ends_with_newline": raw.endswith((b"\n", b"\r")),
        "blank_lines": len(lines) - len(records),
        "nonempty_records": len(records),
        "unique_raw": len(unique_raw),
        "raw_duplicates": len(records) - len(unique_raw),
        "valid_records": len(valid_canonical),
        "invalid_records": len(invalid),
        "unique_canonical": len(unique_canonical),
        "canonical_duplicates": len(valid_canonical) - len(unique_canonical),
        "invalid_examples": invalid[:20],
    }
    return report, records, unique_canonical


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--stock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target_report, target_records, canonical_targets = audit_file(args.targets)
    stock_report, _, canonical_stock = audit_file(args.stock)

    target_in_stock = canonical_targets & canonical_stock
    report = {
        "schema": "dgta-paroutes-asset-audit-v1",
        "purpose": "Freeze and validate PaRoutes assets before any search tuning.",
        "targets": target_report,
        "stock": stock_report,
        "cross_checks": {
            "unique_targets_in_stock": len(target_in_stock),
            "unique_targets_not_in_stock": len(canonical_targets - canonical_stock),
            "target_in_stock_fraction": (
                len(target_in_stock) / len(canonical_targets)
                if canonical_targets
                else 0.0
            ),
            "target_in_stock_examples": sorted(target_in_stock)[:20],
        },
        "interpretation": {
            "record_count": (
                "nonempty_records is authoritative; wc -l can be one lower when the "
                "last record has no trailing newline"
            ),
            "canonicalization": (
                "RDKit canonical isomeric SMILES after removing atom-map numbers"
            ),
            "target_stock_overlap": (
                "Targets already present in stock are trivial zero-step cases and must "
                "be excluded from search-rate denominators or reported separately"
            ),
        },
    }

    # Preserve the source order check explicitly without writing target contents.
    report["targets"]["source_order_records"] = len(target_records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
