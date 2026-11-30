#!/usr/bin/env python3
"""Create a deterministic PaRoutes development subset without inspecting outcomes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def selection_hash(salt: str, source_index: int, smiles: str) -> str:
    value = f"{salt}\0{source_index}\0{smiles}".encode("utf-8")
    return hashlib.sha256(value).hexdigest()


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dev-size", type=int, default=50)
    parser.add_argument("--salt", default="dgta-paroutes-n5-dev-v1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = [
        line.strip()
        for line in args.targets.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if len(records) != len(set(records)):
        raise RuntimeError("Target source contains duplicate raw SMILES; audit it first")
    if not 0 < args.dev_size < len(records):
        raise ValueError("--dev-size must be between 1 and target_count - 1")

    ranked = sorted(
        (
            selection_hash(args.salt, source_index, smiles),
            source_index,
            smiles,
        )
        for source_index, smiles in enumerate(records)
    )
    selected = ranked[: args.dev_size]
    dev_rows = [
        {
            "target_id": f"paroutes-n5-{source_index:05d}",
            "product_smiles": smiles,
            "source_index": source_index,
            "selection_hash": digest,
            "split": "development",
        }
        for digest, source_index, smiles in selected
    ]

    dev_path = args.output_dir / "dev_targets.jsonl"
    smoke_path = args.output_dir / "smoke_target.json"
    manifest_path = args.output_dir / "split_manifest.json"
    atomic_write_text(
        dev_path,
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in dev_rows),
    )
    write_json(smoke_path, dev_rows[0])

    manifest = {
        "schema": "dgta-paroutes-deterministic-split-v1",
        "source": {
            "path": str(args.targets),
            "sha256": sha256_file(args.targets),
            "records": len(records),
        },
        "selection": {
            "method": "ascending SHA-256 of salt, zero-based source index, and raw SMILES",
            "salt": args.salt,
            "development_records": len(dev_rows),
            "reserved_records": len(records) - len(dev_rows),
            "outcomes_or_labels_inspected": False,
        },
        "outputs": {
            "development": {
                "path": str(dev_path),
                "sha256": sha256_file(dev_path),
            },
            "smoke_target": {
                "path": str(smoke_path),
                "sha256": sha256_file(smoke_path),
                "target_id": dev_rows[0]["target_id"],
            },
        },
        "policy": (
            "Only the 50-record development subset may be used for search design or "
            "hyperparameter selection. Reserved target outcomes remain unopened."
        ),
    }
    write_json(manifest_path, manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
