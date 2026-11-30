"""Check that the archived planning/training sources have not been rewritten."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / "source_manifest.json").read_text(encoding="utf-8"))
    failed = []
    for row in manifest["files"]:
        p = ROOT / row["path"]
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != row["sha256"]:
            failed.append(row["path"])
    if failed:
        raise SystemExit("Source identity mismatch: " + ", ".join(failed))
    print(f"PASS: {len(manifest['files'])} original source identities")


if __name__ == "__main__":
    main()
