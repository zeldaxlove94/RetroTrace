#!/usr/bin/env python3
"""Small regression test for the Phase-34 published CSV stock loader."""

from __future__ import annotations

import tempfile
import types
import sys
from pathlib import Path

from rdkit import Chem


def canonical_molecule(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


# Isolate the stock-loader regression test from the GPU/model dependencies of
# the production single-step expander.
sys.modules["single_step_expander"] = types.SimpleNamespace(
    canonical_molecule=canonical_molecule
)

from weighted_astar import load_stock


def main() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        csv_path = root / "origin_dict.csv"
        csv_path.write_text("mol,cost\nCCO,1\nCCN,2\nCCO,3\n", encoding="utf-8")
        stock, audit = load_stock(csv_path)
        assert stock == {"CCO", "CCN"}
        assert audit["lines"] == 3
        assert audit["unique_canonical"] == 2
        assert audit["invalid"] == 0
        assert audit["format"] == "published_csv_raw_canonical"

        text_path = root / "stock.txt"
        text_path.write_text("C(C)O\nCCN\n", encoding="utf-8")
        text_stock, text_audit = load_stock(text_path)
        assert text_stock == {"CCO", "CCN"}
        assert text_audit["unique_canonical"] == 2

    print(
        {
            "status": "PASS",
            "checks": [
                "published_csv_mol_column",
                "raw_canonical_membership",
                "duplicate_collapse",
                "legacy_text_stock_unchanged",
            ],
        }
    )


if __name__ == "__main__":
    main()
