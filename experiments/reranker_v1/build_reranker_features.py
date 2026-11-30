#!/usr/bin/env python
"""Build leakage-safe candidate-level features for the DGTA reranker."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import Descriptors


def rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def keyed(path: Path) -> dict[str, dict]:
    output = {}
    for row in rows(path):
        reaction_id = str(row.get("reaction_id"))
        if reaction_id in output:
            raise RuntimeError(f"Duplicate reaction_id in {path}: {reaction_id}")
        output[reaction_id] = row
    if not output:
        raise RuntimeError(f"No records in {path}")
    return output


def finite(value) -> float:
    result = float(value) if value is not None else 0.0
    if not math.isfinite(result):
        raise ValueError(f"Non-finite feature value: {value}")
    return result


def mol_features(smiles: str) -> dict[str, float]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid canonical SMILES: {smiles}")
    atoms = list(mol.GetAtoms())
    return {
        "components": float(len(Chem.GetMolFrags(mol))),
        "atoms": float(mol.GetNumAtoms()),
        "heavy_atoms": float(mol.GetNumHeavyAtoms()),
        "bonds": float(mol.GetNumBonds()),
        "rings": float(mol.GetRingInfo().NumRings()),
        "aromatic_atoms": float(sum(atom.GetIsAromatic() for atom in atoms)),
        "hetero_atoms": float(
            sum(atom.GetAtomicNum() not in (1, 6) for atom in atoms)
        ),
        "formal_charge": float(sum(atom.GetFormalCharge() for atom in atoms)),
        "absolute_formal_charge": float(
            sum(abs(atom.GetFormalCharge()) for atom in atoms)
        ),
        "radical_electrons": float(
            sum(atom.GetNumRadicalElectrons() for atom in atoms)
        ),
        "molecular_weight": float(Descriptors.MolWt(mol)),
    }


def branch_features(
    branch: str,
    candidates: list[dict],
    canonical: str,
) -> dict[str, float]:
    matches = [item for item in candidates if item.get("canonical") == canonical]
    if not matches:
        return {
            f"{branch}_present": 0.0,
            f"{branch}_rank": 0.0,
            f"{branch}_reciprocal_rank": 0.0,
            f"{branch}_occurrences": 0.0,
            f"{branch}_sequence_score": 0.0,
            f"{branch}_sequence_score_margin": 0.0,
            f"{branch}_sum_logprob": 0.0,
            f"{branch}_mean_logprob": 0.0,
            f"{branch}_mean_logprob_margin": 0.0,
            f"{branch}_output_tokens": 0.0,
        }
    best = min(matches, key=lambda item: int(item["rank"]))
    branch_top = candidates[0]
    rank = int(best["rank"])
    score = finite(best.get("sequence_score"))
    top_score = finite(branch_top.get("sequence_score"))
    mean_logprob = finite(best.get("mean_logprob"))
    top_mean_logprob = finite(branch_top.get("mean_logprob"))
    return {
        f"{branch}_present": 1.0,
        f"{branch}_rank": float(rank),
        f"{branch}_reciprocal_rank": 1.0 / rank,
        f"{branch}_occurrences": float(len(matches)),
        f"{branch}_sequence_score": score,
        f"{branch}_sequence_score_margin": score - top_score,
        f"{branch}_sum_logprob": finite(best.get("sum_logprob")),
        f"{branch}_mean_logprob": mean_logprob,
        f"{branch}_mean_logprob_margin": mean_logprob - top_mean_logprob,
        f"{branch}_output_tokens": finite(best.get("output_tokens")),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--edit-candidates", type=Path, required=True)
    parser.add_argument("--product-candidates", type=Path, required=True)
    parser.add_argument("--gate-features", type=Path, required=True)
    parser.add_argument("--source-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()

    edit_rows = keyed(args.edit_candidates)
    product_rows = keyed(args.product_candidates)
    gate_rows = keyed(args.gate_features)
    source_rows = keyed(args.source_file)
    record_ids = set(edit_rows)
    for name, values in (
        ("product", product_rows),
        ("gate", gate_rows),
        ("source", source_rows),
    ):
        if set(values) != record_ids:
            raise RuntimeError(
                f"Record mismatch for {name}: expected {len(record_ids)}, "
                f"found {len(values)}"
            )

    counts = Counter()
    feature_names = None
    output_rows = []
    for reaction_id in sorted(record_ids):
        edit = edit_rows[reaction_id]
        product = product_rows[reaction_id]
        gate = gate_rows[reaction_id]
        source = source_rows[reaction_id]
        if edit.get("target_canonical") != product.get("target_canonical"):
            raise RuntimeError(f"Target mismatch for {reaction_id}")
        target = edit["target_canonical"]
        edit_candidates = edit["candidates"]
        product_candidates = product["candidates"]
        canonicals = sorted(
            {
                item["canonical"]
                for item in [*edit_candidates, *product_candidates]
                if item.get("canonical")
            }
        )
        if not canonicals:
            raise RuntimeError(f"No valid candidate for {reaction_id}")

        product_smiles = source.get("product_smiles") or source.get(
            "mapped_product_smiles", ""
        )
        product_chem = mol_features(product_smiles)
        dgta = {f"dgta_{key}": finite(value) for key, value in gate["features"].items()}
        metadata = {
            "reranker_cohort": source.get("reranker_cohort"),
            "template_seen_in_train_vocab": bool(
                source.get("template_seen_in_train_vocab")
            ),
            "predicted_edit_exact": bool(
                gate.get("label_predicted_edit_exact")
            ),
        }
        candidate_rows = []
        for canonical in canonicals:
            features = {}
            features.update(branch_features("edit", edit_candidates, canonical))
            features.update(
                branch_features("product", product_candidates, canonical)
            )
            features["cross_branch_support"] = (
                features["edit_present"] * features["product_present"]
            )
            candidate_chem = mol_features(canonical)
            for key, value in candidate_chem.items():
                features[f"candidate_{key}"] = value
                features[f"candidate_minus_product_{key}"] = (
                    value - product_chem[key]
                )
                features[f"absolute_candidate_minus_product_{key}"] = abs(
                    value - product_chem[key]
                )
            features.update(dgta)
            if feature_names is None:
                feature_names = sorted(features)
            elif sorted(features) != feature_names:
                raise RuntimeError(f"Feature schema mismatch for {reaction_id}")
            label = canonical == target
            candidate_rows.append(
                {
                    "canonical": canonical,
                    "canonical_exact": label,
                    "sources": [
                        branch
                        for branch in ("edit", "product")
                        if features[f"{branch}_present"]
                    ],
                    "features": {name: features[name] for name in feature_names},
                }
            )
            counts["candidate_rows"] += 1
            counts["positive_candidate_rows"] += label
            counts["cross_branch_candidates"] += bool(
                features["cross_branch_support"]
            )
        oracle = any(item["canonical_exact"] for item in candidate_rows)
        counts["records"] += 1
        counts["oracle_records"] += oracle
        counts[f"cohort_{metadata['reranker_cohort']}"] += 1
        output_rows.append(
            {
                "reaction_id": reaction_id,
                "target_canonical": target,
                "metadata": metadata,
                "oracle_reachable": oracle,
                "candidates": candidate_rows,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for row in output_rows:
            stream.write(json.dumps(row) + "\n")
    audit = {
        "purpose": "leakage-safe candidate-level reranker features",
        "inputs": {
            name: {"path": str(path), "sha256": sha256(path)}
            for name, path in (
                ("edit_candidates", args.edit_candidates),
                ("product_candidates", args.product_candidates),
                ("gate_features", args.gate_features),
                ("source_file", args.source_file),
            )
        },
        "counts": dict(counts),
        "rates": {
            "oracle_reachable": counts["oracle_records"] / counts["records"],
            "positive_candidates": (
                counts["positive_candidate_rows"] / counts["candidate_rows"]
            ),
        },
        "feature_count": len(feature_names or []),
        "feature_names": feature_names,
        "leakage_policy": {
            "excluded_from_features": [
                "target_canonical",
                "canonical_exact",
                "predicted_edit_exact",
                "true template identity",
                "template_seen_in_train_vocab",
                "reranker_cohort",
            ],
            "diagnostic_only_metadata": [
                "predicted_edit_exact",
                "template_seen_in_train_vocab",
                "reranker_cohort",
            ],
        },
        "output": str(args.output),
        "output_sha256": sha256(args.output),
    }
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.audit.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
