#!/usr/bin/env python
"""Select a deterministic non-stock development product for control-flow smoke."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from rdkit import Chem

from single_step_expander import canonical_molecule


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--stock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-heavy-atoms", type=int, default=15)
    parser.add_argument("--max-heavy-atoms", type=int, default=50)
    args = parser.parse_args()

    stock = set()
    with args.stock.open(encoding="utf-8") as stream:
        for line in stream:
            canonical = canonical_molecule(line.strip())
            if canonical:
                stock.add(canonical)

    selected = None
    inspected = 0
    with args.source.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            inspected += 1
            row = json.loads(line)
            product = canonical_molecule(
                row.get("product_smiles") or row.get("mapped_product_smiles", "")
            )
            mol = Chem.MolFromSmiles(product) if product else None
            if mol is None or product in stock:
                continue
            heavy = mol.GetNumHeavyAtoms()
            if not args.min_heavy_atoms <= heavy <= args.max_heavy_atoms:
                continue
            selected = {
                "target_id": str(row.get("reaction_id") or f"source-row-{inspected}"),
                "product_smiles": product,
                "heavy_atoms": heavy,
                "policy": "CONTROL_FLOW_SMOKE_ONLY",
                "selection": (
                    "first valid source product in file order within the heavy-atom "
                    "range and absent from the canonicalized smoke stock"
                ),
                "source": str(args.source),
                "source_sha256": sha256(args.source),
                "stock": str(args.stock),
                "stock_sha256": sha256(args.stock),
            }
            break
    if selected is None:
        raise RuntimeError("No eligible non-stock smoke target found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(selected, indent=2), encoding="utf-8")
    print(json.dumps(selected, indent=2), flush=True)


if __name__ == "__main__":
    main()
