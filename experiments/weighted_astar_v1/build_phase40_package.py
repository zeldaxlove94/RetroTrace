#!/usr/bin/env python3
"""Build a source-only Phase-40 deployment archive, preserving exact bytes."""

import hashlib
import json
import zipfile
from pathlib import Path

from phase40_integrity_chembl_protocol import PACKAGE_FILES


def main() -> None:
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    output = root / "weighted_astar_v1_phase40_integrity_chembl1000_v1.zip"
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in PACKAGE_FILES:
            source = here / name
            archive.write(source, source.relative_to(root).as_posix())
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(PACKAGE_FILES)
        for name in PACKAGE_FILES:
            source = here / name
            assert archive.read(source.relative_to(root).as_posix()) == source.read_bytes()
    print(json.dumps({"path": str(output), "files": len(PACKAGE_FILES),
                      "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
