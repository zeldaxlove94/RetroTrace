#!/usr/bin/env python
"""Prepare deterministic chat SFT data for precursor completion.

The edit-conditioned task trains a language model to restore atom states and
leaving groups after DGTA supplies a product and retrosynthetic graph edits.
The product-only control measures how much the edit signal contributes.

Only Closed-v2 train and validation are accepted.  Open validation remains a
development evaluation set, and no locked test data are read here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


SYSTEM_PROMPT = (
    "You are a retrosynthesis precursor completion model. "
    "Return only one dot-separated precursor SMILES string. "
    "Do not add explanations, markdown, or reaction arrows."
)


def order_value(value):
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def format_order(value: float) -> str:
    names = {1.0: "single", 1.5: "aromatic", 2.0: "double", 3.0: "triple"}
    return names.get(value, f"order_{value:g}")


def normalized_edits(row: dict) -> list[str]:
    actions = []
    for edit in row.get("product_bond_edits", []):
        maps = edit.get("atom_maps", [])
        if not isinstance(maps, list) or len(maps) != 2:
            continue
        try:
            atom_a, atom_b = sorted((int(maps[0]), int(maps[1])))
        except (TypeError, ValueError):
            continue
        product_order = order_value(edit.get("product_order"))
        reactant_order = order_value(edit.get("reactant_order"))
        if product_order is not None and reactant_order is None:
            action = f"DELETE_BOND atoms={atom_a},{atom_b}"
        elif product_order is None and reactant_order is not None:
            action = (
                f"ADD_BOND atoms={atom_a},{atom_b} "
                f"reactant_order={format_order(reactant_order)}"
            )
        elif (
            product_order is not None
            and reactant_order is not None
            and not math.isclose(product_order, reactant_order, abs_tol=1e-6)
        ):
            action = (
                f"SET_BOND_ORDER atoms={atom_a},{atom_b} "
                f"reactant_order={format_order(reactant_order)}"
            )
        else:
            continue
        actions.append(action)
    return sorted(set(actions))


def target_precursors(row: dict) -> str:
    components = []
    reactants = row.get("reactant_smiles")
    if not isinstance(reactants, list):
        return ""
    for entry in reactants:
        components.extend(part for part in str(entry).split(".") if part)
    return ".".join(sorted(components))


def edit_prompt(row: dict, actions: list[str]) -> str:
    product = row.get("mapped_product_smiles") or row.get("product_smiles", "")
    center_maps = []
    for value in row.get("reaction_center_atom_maps", []):
        try:
            center_maps.append(int(value))
        except (TypeError, ValueError):
            continue
    centers = ",".join(str(value) for value in sorted(set(center_maps))) or "none"
    edits = "\n".join(f"- {action}" for action in actions) if actions else "- NONE"
    return (
        "Generate the reactant precursors for this single-step retrosynthesis.\n"
        f"Atom-mapped product SMILES: {product}\n"
        f"Reaction-center atom maps: {centers}\n"
        f"Retrosynthetic graph edits:\n{edits}\n"
        "Answer with precursor SMILES only."
    )


def product_prompt(row: dict) -> str:
    product = row.get("product_smiles") or row.get("mapped_product_smiles", "")
    return (
        "Generate the reactant precursors for this single-step retrosynthesis.\n"
        f"Product SMILES: {product}\n"
        "Answer with precursor SMILES only."
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                yield line_number, json.loads(line)


def build_example(row: dict, mode: str, actions: list[str], target: str) -> dict:
    prompt = edit_prompt(row, actions) if mode == "edit_conditioned" else product_prompt(row)
    template_index = int(row.get("template_index", -1))
    return {
        "reaction_id": row.get("reaction_id"),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": target},
        ],
        "metadata": {
            "split": row.get("split"),
            "mode": mode,
            "template_index": template_index,
            "template_seen_in_train_vocab": template_index >= 0,
            "full_train_template_frequency": int(row.get("full_train_template_frequency", 0)),
            "num_pair_edits": len(actions),
            "has_pair_edits": bool(actions),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("edit_conditioned", "product_only", "both"),
        default="both",
    )
    parser.add_argument("--max-records", type=int)
    args = parser.parse_args()

    modes = ("edit_conditioned", "product_only") if args.mode == "both" else (args.mode,)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit = {
        "input_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "splits": {},
        "definitions": {
            "edit_conditioned": "mapped product + oracle reaction-center maps + normalized product bond edits -> precursor SMILES",
            "product_only": "product SMILES -> precursor SMILES control",
            "target": "sorted dot-separated Stage-7 reactant_smiles components",
            "data_policy": "Closed-v2 train and validation only; no Open or locked test records",
        },
    }

    for split in ("train", "validation"):
        source = args.input_dir / f"{split}.model.jsonl"
        if not source.exists():
            raise FileNotFoundError(source)
        paths = {
            mode: args.output_dir / f"{split}.{mode}.jsonl"
            for mode in modes
        }
        streams = {mode: path.open("w", encoding="utf-8") for mode, path in paths.items()}
        counts = Counter()
        try:
            for _, row in rows(source):
                if args.max_records is not None and counts["written"] >= args.max_records:
                    break
                counts["seen"] += 1
                target = target_precursors(row)
                product = row.get("mapped_product_smiles") or row.get("product_smiles", "")
                if not target or not product:
                    counts["rejected_missing_product_or_target"] += 1
                    continue
                actions = normalized_edits(row)
                counts["with_pair_edits"] += bool(actions)
                counts["without_pair_edits"] += not actions
                for mode, stream in streams.items():
                    stream.write(json.dumps(build_example(row, mode, actions, target)) + "\n")
                counts["written"] += 1
        finally:
            for stream in streams.values():
                stream.close()

        audit["splits"][split] = {
            "source": str(source),
            "counts": dict(counts),
            "outputs": {
                mode: {"path": str(path), "sha256": sha256(path)}
                for mode, path in paths.items()
            },
        }

    audit_path = args.output_dir / "audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
