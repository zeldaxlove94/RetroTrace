#!/usr/bin/env python3
"""Export only the two unresolved existing route records and stock evidence.

CPU-only read operation. No model, search, or modification of frozen outputs.
"""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from rdkit import Chem, rdBase

EXPECTED_SUMMARY = "f87f2ba7f5df92cf0d80b5a117e57da472c48ef4b5b75bca9a70453c7e26fa80"
EXPECTED_STOCK = "199ec2d9fad0638c3ae53f2ea091dcd6bf9207a938b12ae1aa9429c37dd097af"
EXPECTED_RAW = {"paroutes-n5-04818": "54b4c3e06e8657d437c483d04c06bcd039c16924a1ffa914c3be34144b019382",
                "paroutes-n5-01257": "6e6fa7839b13cb6b15248eb71556f2731e35cd963993375a2eeb56541165477a"}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("work/weighted_astar_route_analysis_v1/phase42_existing_routes_v1/summary.json"))
    parser.add_argument("--stock", type=Path, default=Path("/home/lyq/deepseek/PaRoutes-main/data/n5-stock.txt"))
    parser.add_argument("--output", type=Path, default=Path("phase42_review2_existing_routes.zip"))
    args = parser.parse_args()
    if args.output.exists():
        raise RuntimeError(f"Refusing to overwrite {args.output}")
    if sha(args.summary) != EXPECTED_SUMMARY or sha(args.stock) != EXPECTED_STOCK:
        raise RuntimeError("Frozen analysis/stock hash mismatch")
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    issues = summary["route_audit"]["issues"]
    if {i["target_id"] for i in issues} != set(EXPECTED_RAW) or len(issues) != 2:
        raise RuntimeError("Expected exactly the two recorded topology-review targets")
    payloads, queries = {}, set()
    for issue in issues:
        target = issue["target_id"]
        path = Path(issue["raw_result"]["path"])
        if sha(path) != EXPECTED_RAW[target]:
            raise RuntimeError(f"Raw route changed: {target}")
        raw_bytes = path.read_bytes()
        raw = json.loads(raw_bytes)
        if raw["target"]["target_id"] != target:
            raise RuntimeError("Raw ID mismatch")
        payloads[f"raw/{target}.json"] = raw_bytes
        queries.add(canonical(raw["target"]["product_smiles"]))
        for reaction in raw["result"]["first_route"]["reactions"]:
            queries.add(canonical(reaction["product"]))
            queries.update(canonical(s) for s in reaction["reactants"])
    stock = set()
    with args.stock.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                value = canonical(line.strip())
                if value in queries:
                    stock.add(value)
    manifest = {"purpose": "Review two existing unordered route exports; no search or endpoint changes.",
                "rdkit_version": rdBase.rdkitVersion, "summary_sha256": EXPECTED_SUMMARY,
                "stock": {"path": str(args.stock), "sha256": EXPECTED_STOCK, "policy": "canonicalized text as in runner",
                          "all_queried_membership": {s: s in stock for s in sorted(queries)}},
                "raw_sha256": EXPECTED_RAW, "issues": issues}
    payloads["review_manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    with zipfile.ZipFile(args.output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, value in payloads.items():
            archive.writestr(name, value)
    with zipfile.ZipFile(args.output) as archive:
        assert archive.testzip() is None
        assert all(archive.read(name) == value for name, value in payloads.items())
    print(json.dumps({"status": "EXPORTED", "targets": sorted(EXPECTED_RAW), "queried_molecules": len(queries),
                      "output": str(args.output), "bytes": args.output.stat().st_size, "sha256": sha(args.output)}, indent=2))


if __name__ == "__main__":
    main()
