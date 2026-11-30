#!/usr/bin/env python3
"""Check the narrow read-only review exporter with synthetic existing files."""
import contextlib
import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path
from unittest.mock import patch
import collect_phase42_review2 as exporter


def main():
    parent = (Path.cwd() / "tmp/phase42_review2_export_test").resolve()
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as temp:
        root = Path(temp).resolve()
        assert root.parent == parent
        stock = root / "stock.txt"
        stock.write_text("CC=O\n", encoding="utf-8")
        issues, hashes = [], {}
        for target in exporter.EXPECTED_RAW:
            path = root / f"{target}.json"
            value = {"target": {"target_id": target, "product_smiles": "CCO"}, "result": {"first_route": {
                "reactions": [{"product": "CCO", "reactants": ["CC=O"]}]}}}
            path.write_text(json.dumps(value), encoding="utf-8")
            hashes[target] = exporter.sha(path)
            issues.append({"target_id": target, "raw_result": {"path": str(path), "sha256": hashes[target]}})
        summary = root / "summary.json"
        summary.write_text(json.dumps({"route_audit": {"issues": issues}}), encoding="utf-8")
        output = root / "packet.zip"
        argv = ["collect", "--summary", str(summary), "--stock", str(stock), "--output", str(output)]
        with patch.object(exporter, "EXPECTED_RAW", hashes), patch.object(exporter, "EXPECTED_STOCK", exporter.sha(stock)), patch.object(exporter, "EXPECTED_SUMMARY", exporter.sha(summary)), patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            exporter.main()
            with zipfile.ZipFile(output) as archive:
                assert archive.testzip() is None
                manifest = json.loads(archive.read("review_manifest.json"))
                assert manifest["stock"]["all_queried_membership"] == {"CC=O": True, "CCO": False}
                for target in hashes:
                    assert archive.read(f"raw/{target}.json") == (root / f"{target}.json").read_bytes()
            try:
                exporter.main()
            except RuntimeError as exc:
                assert "overwrite" in str(exc)
            else:
                raise AssertionError("Must not overwrite packet")
            argv[-1] = str(root / "second.zip")
            (root / f"{next(iter(hashes))}.json").write_text("{}", encoding="utf-8")
            try:
                exporter.main()
            except RuntimeError as exc:
                assert "changed" in str(exc)
            else:
                raise AssertionError("Must reject changed raw input")
            assert not (root / "second.zip").exists()
    print("PASS: exact raw bytes, full queried stock membership, no overwrite, changed-input rejection")


if __name__ == "__main__":
    main()
