#!/usr/bin/env python3
"""Freeze the untouched PaRoutes n5 evaluation cohort and search pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from rdkit import Chem, RDLogger


RDLogger.DisableLog("rdApp.error")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def canonical(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None or mol.GetNumAtoms() == 0:
        return ""
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--development-targets", type=Path, required=True)
    parser.add_argument("--stock", type=Path, required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--syntheseus-commit", required=True)
    parser.add_argument("--paroutes-commit", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_targets = [
        line.strip()
        for line in args.targets.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if len(raw_targets) != 10000:
        raise RuntimeError(f"Expected 10000 PaRoutes targets, found {len(raw_targets)}")
    canonical_targets = [canonical(value) for value in raw_targets]
    invalid = [index for index, value in enumerate(canonical_targets) if not value]
    if invalid:
        raise RuntimeError(f"Invalid target records: {invalid[:10]}")
    if len(set(canonical_targets)) != len(canonical_targets):
        raise RuntimeError("Canonical target duplicates detected")

    development = [
        json.loads(line)
        for line in args.development_targets.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(development) != 50:
        raise RuntimeError(f"Expected 50 development targets, found {len(development)}")
    development_indices = {int(row["source_index"]) for row in development}
    if len(development_indices) != len(development):
        raise RuntimeError("Duplicate development source_index values")
    for row in development:
        index = int(row["source_index"])
        expected_id = f"paroutes-n5-{index:05d}"
        if str(row["target_id"]) != expected_id:
            raise RuntimeError(f"Development ID/index mismatch: {row['target_id']}")
        if canonical(row["product_smiles"]) != canonical_targets[index]:
            raise RuntimeError(f"Development target/source mismatch: {expected_id}")

    locked_rows = [
        {
            "target_id": f"paroutes-n5-{index:05d}",
            "product_smiles": raw_targets[index],
            "source_index": index,
        }
        for index in range(len(raw_targets))
        if index not in development_indices
    ]
    if len(locked_rows) != 9950:
        raise RuntimeError(f"Expected 9950 locked targets, found {len(locked_rows)}")

    stock_values = [
        canonical(line)
        for line in args.stock.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if any(not value for value in stock_values):
        raise RuntimeError("Invalid stock record detected")
    stock = set(stock_values)
    locked_canonical = {
        canonical_targets[int(row["source_index"])] for row in locked_rows
    }
    locked_stock_overlap = sorted(locked_canonical & stock)
    if locked_stock_overlap:
        raise RuntimeError("Locked targets overlap stock")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    locked_path = args.output_dir / "locked_targets.jsonl"
    atomic_jsonl(locked_path, locked_rows)

    repo_root = args.repo_root.resolve()
    code_relpaths = [
        "experiments/weighted_astar_v1/single_step_expander.py",
        "experiments/weighted_astar_v1/syntheseus_adapter.py",
        "experiments/weighted_astar_v1/weighted_astar.py",
        "experiments/weighted_astar_v1/run_weighted_astar_pilot.py",
        "experiments/weighted_astar_v1/run_syntheseus_retrostar_pilot.py",
    ]
    code = {}
    for relative in code_relpaths:
        path = repo_root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        code[relative] = {"path": str(path), "sha256": sha256_file(path)}

    model_manifest = json.loads(args.model_manifest.read_text(encoding="utf-8"))
    manifest = {
        "schema": "dgta-paroutes-locked-search-eval-v1",
        "claim_policy": "LOCKED_EVALUATION_INPUTS_ONLY_NO_OUTCOMES_INSPECTED",
        "selection": {
            "definition": "All PaRoutes n5 targets except the frozen 50-target development cohort.",
            "source_records": len(raw_targets),
            "development_excluded": len(development_indices),
            "locked_records": len(locked_rows),
            "source_order_preserved": True,
            "outcomes_or_route_labels_inspected": False,
        },
        "assets": {
            "targets": {
                "path": str(args.targets),
                "sha256": sha256_file(args.targets),
            },
            "development_targets": {
                "path": str(args.development_targets),
                "sha256": sha256_file(args.development_targets),
                "target_ids": sorted(str(row["target_id"]) for row in development),
            },
            "locked_targets": {
                "path": str(locked_path),
                "sha256": sha256_file(locked_path),
                "records": len(locked_rows),
            },
            "stock": {
                "path": str(args.stock),
                "sha256": sha256_file(args.stock),
                "unique_canonical": len(stock),
                "locked_target_overlap": len(locked_stock_overlap),
            },
            "model_manifest": {
                "path": str(args.model_manifest),
                "sha256": sha256_file(args.model_manifest),
                "fingerprint": model_manifest["fingerprint"],
            },
        },
        "software": {
            "syntheseus_commit": args.syntheseus_commit,
            "paroutes_commit": args.paroutes_commit,
            "code": code,
        },
        "frozen_pipeline": {
            "stage_1": {
                "algorithm": "AND-state Weighted A*",
                "weight": 1.5,
                "heuristic": "complexity",
                "step_penalty": 0.0,
                "branch_mode": "dual",
                "probability_mode": "global_softmax",
                "max_expansion_requests": 100,
                "max_depth": None,
                "time_limit_seconds": 300.0,
            },
            "stage_2_on_failure": {
                "algorithm": "Syntheseus Retro*-0",
                "value_function": "constant_zero",
                "branch_mode": "dual",
                "probability_mode": "global_softmax",
                "model_call_limit": 100,
                "time_limit_seconds": 300.0,
            },
            "stage_3_on_failure": {
                "algorithm": "Syntheseus Retro*-0",
                "value_function": "constant_zero",
                "branch_mode": "dual",
                "probability_mode": "branch_conditional_max",
                "model_call_limit": 100,
                "time_limit_seconds": 300.0,
            },
            "seed": 42,
            "tuning_policy": "No further parameter tuning after this manifest is written.",
        },
    }
    manifest_path = args.output_dir / "lock_manifest.json"
    atomic_json(manifest_path, manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
