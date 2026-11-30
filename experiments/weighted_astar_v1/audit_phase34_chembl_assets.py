#!/usr/bin/env python3
"""Freeze and audit the Phase-34 ChEMBL-1000 targets and eMolecules stock."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import pickle
import pickletools
import tempfile
from pathlib import Path
from typing import Any, Iterable

from rdkit import Chem


EXPECTED_TARGET_SHA256 = (
    "46914fd9b5017d035a839acd09a38928133449c4fcc5106f06ec586363302a81"
)
EXPECTED_STOCK_SHA256 = (
    "92b490c76e741212c82e177b22a89687aab0e53c4c78772aed333e540d0e38d8"
)
EXPECTED_TARGET_RECORDS = 1_000
EXPECTED_STOCK_RECORDS = 23_081_629
PILOT_SALT = "dgta-phase34-chembl1000-locked-pilot-v1"

# The published ChEMBL-1000 artifact is a protocol-5 pickle containing only
# nested Python lists and strings. Refuse every opcode capable of importing or
# constructing executable Python objects before restricted deserialization.
ALLOWED_PICKLE_OPCODES = {
    "PROTO",
    "FRAME",
    "EMPTY_LIST",
    "MEMOIZE",
    "SHORT_BINUNICODE",
    "APPEND",
    "APPENDS",
    "MARK",
    "STOP",
}


class RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        raise pickle.UnpicklingError(
            f"Global lookup is forbidden while reading benchmark assets: {module}.{name}"
        )

    def persistent_load(self, pid: object) -> Any:
        raise pickle.UnpicklingError(
            f"Persistent IDs are forbidden while reading benchmark assets: {pid!r}"
        )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonicalize(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def load_targets(path: Path) -> tuple[list[str], dict[str, Any]]:
    blob = path.read_bytes()
    opcode_counts: dict[str, int] = {}
    forbidden: set[str] = set()
    for opcode, _, _ in pickletools.genops(blob):
        opcode_counts[opcode.name] = opcode_counts.get(opcode.name, 0) + 1
        if opcode.name not in ALLOWED_PICKLE_OPCODES:
            forbidden.add(opcode.name)
    if forbidden:
        raise RuntimeError(
            "Target pickle contains non-whitelisted opcodes: " + ", ".join(sorted(forbidden))
        )

    value = RestrictedUnpickler(io.BytesIO(blob)).load()
    if not isinstance(value, list):
        raise RuntimeError("Target pickle must contain one top-level list")

    raw_targets: list[str] = []
    for index, record in enumerate(value):
        if not (
            isinstance(record, list)
            and len(record) == 1
            and isinstance(record[0], str)
            and record[0].strip()
        ):
            raise RuntimeError(
                f"Target record {index} is not a singleton non-empty SMILES list"
            )
        raw_targets.append(record[0].strip())

    canonical_targets: list[str] = []
    invalid: list[dict[str, Any]] = []
    for source_index, smiles in enumerate(raw_targets):
        canonical = canonicalize(smiles)
        if canonical is None:
            invalid.append({"source_index": source_index, "smiles": smiles})
        else:
            canonical_targets.append(canonical)

    report = {
        "path": str(path),
        "sha256": sha256_file(path),
        "bytes": len(blob),
        "pickle_opcode_counts": dict(sorted(opcode_counts.items())),
        "pickle_opcode_whitelist_passed": not forbidden,
        "records": len(raw_targets),
        "unique_raw": len(set(raw_targets)),
        "raw_duplicates": len(raw_targets) - len(set(raw_targets)),
        "valid_records": len(canonical_targets),
        "invalid_records": len(invalid),
        "invalid_examples": invalid[:20],
        "unique_canonical": len(set(canonical_targets)),
        "canonical_duplicates": len(canonical_targets) - len(set(canonical_targets)),
        "raw_equals_canonical": sum(
            raw == canonical
            for raw, canonical in zip(raw_targets, canonical_targets, strict=True)
        )
        if not invalid
        else None,
    }
    return canonical_targets, report


def audit_stock(
    path: Path,
    column: str,
    raw_targets: set[str],
) -> dict[str, Any]:
    records = 0
    blank_values = 0
    target_hits: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or column not in reader.fieldnames:
            raise RuntimeError(
                f"Stock CSV must contain column {column!r}; found {reader.fieldnames!r}"
            )
        for row in reader:
            records += 1
            smiles = (row.get(column) or "").strip()
            if not smiles:
                blank_values += 1
            elif smiles in raw_targets:
                target_hits.add(smiles)

    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "format": "CSV",
        "smiles_column": column,
        "records": records,
        "blank_smiles": blank_values,
        "target_stock_exact_overlap": len(target_hits),
        "target_stock_exact_overlap_examples": sorted(target_hits)[:20],
        "canonicalization_policy": (
            "No stock-wide RDKit rewrite: the published planner uses the canonical mol "
            "strings in origin_dict.csv directly. ChEMBL targets are already RDKit-canonical."
        ),
    }


def iter_training_products(path: Path, product_keys: Iterable[str]) -> Iterable[str]:
    keys = tuple(product_keys)
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("{"):
                value = json.loads(stripped)
                product = next(
                    (
                        value[key]
                        for key in keys
                        if key in value and isinstance(value[key], str)
                    ),
                    None,
                )
                if product is None:
                    raise RuntimeError(
                        f"No product key {keys!r} in training line {line_number}"
                    )
                yield product
            else:
                yield stripped.split("\t", 1)[0]


def audit_training_overlap(
    path: Path | None,
    canonical_targets: set[str],
    product_keys: Iterable[str],
) -> dict[str, Any]:
    if path is None:
        return {
            "status": "not_run",
            "required_before_search": True,
            "reason": "Pass --training-products from the frozen ORD Retro 50K training split.",
        }

    records = 0
    invalid = 0
    canonical_products: set[str] = set()
    for product in iter_training_products(path, product_keys):
        records += 1
        canonical = canonicalize(product)
        if canonical is None:
            invalid += 1
        else:
            canonical_products.add(canonical)
    overlap = canonical_targets & canonical_products
    return {
        "status": "complete",
        "path": str(path),
        "sha256": sha256_file(path),
        "records": records,
        "invalid_products": invalid,
        "unique_canonical_products": len(canonical_products),
        "canonical_target_overlap": len(overlap),
        "canonical_target_overlap_fraction": len(overlap) / len(canonical_targets),
        "canonical_target_overlap_smiles": sorted(overlap),
        "canonical_target_overlap_examples": sorted(overlap)[:20],
    }


def selection_hash(source_index: int, smiles: str) -> str:
    payload = f"{PILOT_SALT}\0{source_index}\0{smiles}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets-pkl", type=Path, required=True)
    parser.add_argument("--stock-csv", type=Path, required=True)
    parser.add_argument("--stock-column", default="mol")
    parser.add_argument("--training-products", type=Path)
    parser.add_argument(
        "--training-product-keys",
        default="product_smiles,product,target_smiles",
        help="Comma-separated JSONL keys tried in order.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pilot-size", type=int, default=100)
    parser.add_argument(
        "--expected-target-sha256", default=EXPECTED_TARGET_SHA256
    )
    parser.add_argument("--expected-stock-sha256", default=EXPECTED_STOCK_SHA256)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    targets, target_report = load_targets(args.targets_pkl)
    if target_report["sha256"] != args.expected_target_sha256:
        raise RuntimeError(
            "Target SHA256 mismatch: "
            f"{target_report['sha256']} != {args.expected_target_sha256}"
        )
    if len(targets) != EXPECTED_TARGET_RECORDS:
        raise RuntimeError(
            f"Expected {EXPECTED_TARGET_RECORDS} targets, found {len(targets)}"
        )
    if target_report["invalid_records"] or target_report["canonical_duplicates"]:
        raise RuntimeError("Targets must be valid and canonically unique")

    stock_report = audit_stock(args.stock_csv, args.stock_column, set(targets))
    if stock_report["sha256"] != args.expected_stock_sha256:
        raise RuntimeError(
            "Stock SHA256 mismatch: "
            f"{stock_report['sha256']} != {args.expected_stock_sha256}"
        )
    if stock_report["records"] != EXPECTED_STOCK_RECORDS:
        raise RuntimeError(
            f"Expected {EXPECTED_STOCK_RECORDS} stock rows, found {stock_report['records']}"
        )
    if stock_report["blank_smiles"]:
        raise RuntimeError("Published stock contains blank SMILES rows")
    if stock_report["target_stock_exact_overlap"]:
        raise RuntimeError("ChEMBL targets overlap the published starting-material stock")

    training_report = audit_training_overlap(
        args.training_products,
        set(targets),
        (key.strip() for key in args.training_product_keys.split(",") if key.strip()),
    )
    if not 0 < args.pilot_size < len(targets):
        raise ValueError("--pilot-size must be between 1 and target_count - 1")

    full_rows = [
        {
            "target_id": f"chembl-1000-{source_index:04d}",
            "product_smiles": smiles,
            "source_index": source_index,
            "benchmark": "ChEMBL-1000",
        }
        for source_index, smiles in enumerate(targets)
    ]
    ranked = sorted(
        (selection_hash(index, smiles), index, smiles)
        for index, smiles in enumerate(targets)
    )
    pilot_rows = [
        {
            "target_id": f"chembl-1000-{index:04d}",
            "product_smiles": smiles,
            "source_index": index,
            "selection_hash": digest,
            "benchmark": "ChEMBL-1000",
            "role": "locked_operational_pilot",
        }
        for digest, index, smiles in ranked[: args.pilot_size]
    ]

    full_path = args.output_dir / "targets.jsonl"
    pilot_path = args.output_dir / "pilot100_targets.jsonl"
    smoke_path = args.output_dir / "smoke_target.json"
    manifest_path = args.output_dir / "assets_audit.json"
    atomic_write_text(
        full_path,
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in full_rows),
    )
    atomic_write_text(
        pilot_path,
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pilot_rows),
    )
    write_json(smoke_path, pilot_rows[0])

    training_complete = training_report["status"] == "complete"
    overlap_count = training_report.get("canonical_target_overlap")
    ready = training_complete
    if not training_complete:
        decision = "NO_GO"
    elif overlap_count:
        decision = "GO_WITH_STRATIFICATION"
    else:
        decision = "GO"
    report = {
        "schema": "dgta-phase34-chembl1000-asset-audit-v1",
        "purpose": (
            "Freeze the second-benchmark assets before any DGTA search and without "
            "using benchmark outcomes for tuning."
        ),
        "claim_policy": "FROZEN_SECOND_BENCHMARK_GENERALIZATION_ONLY",
        "targets": target_report,
        "stock": stock_report,
        "training_overlap": training_report,
        "selection": {
            "full_records": len(full_rows),
            "locked_pilot_records": len(pilot_rows),
            "pilot_method": (
                "ascending SHA-256 of salt, zero-based source index, and canonical SMILES"
            ),
            "pilot_salt": PILOT_SALT,
            "outcomes_or_labels_inspected": False,
            "pilot_policy": (
                "The pilot is an engineering and runtime check only. It cannot change "
                "the frozen DGTA/search parameters or select whether favorable targets "
                "enter the full 1,000-target result."
            ),
        },
        "outputs": {
            "targets": {
                "path": str(full_path),
                "sha256": sha256_file(full_path),
            },
            "pilot100_targets": {
                "path": str(pilot_path),
                "sha256": sha256_file(pilot_path),
            },
            "smoke_target": {
                "path": str(smoke_path),
                "sha256": sha256_file(smoke_path),
                "target_id": pilot_rows[0]["target_id"],
            },
        },
        "go_no_go": {
            "ready_for_search": ready,
            "decision": decision,
            "remaining_gate": (
                None
                if ready
                else "Complete the canonical overlap audit against frozen ORD training products."
            ),
            "reporting_requirement": (
                "Report the complete 1,000-target result and a predeclared split between "
                "training-overlap and non-overlap targets; do not remove targets."
                if training_complete and overlap_count
                else None
            ),
        },
        "frozen_search_policy": (
            "Reuse the final PaRoutes Stage-1 DGTA Dual-5+5 generator-score, "
            "branch-balanced AND-state Weighted A* configuration without retuning."
        ),
    }
    write_json(manifest_path, report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
