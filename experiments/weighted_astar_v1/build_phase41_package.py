#!/usr/bin/env python3
"""Build the Phase-41 source-only server deployment archive."""

import hashlib
import json
import zipfile
from pathlib import Path

from phase41_branch_ablation_protocol import FILES


def main():
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    output = root / "weighted_astar_v1_phase41_filtered_branch_ablation_v1.zip"
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            path = here / name
            archive.write(path, path.relative_to(root).as_posix())
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        for name in FILES:
            path = here / name
            assert archive.read(path.relative_to(root).as_posix()) == path.read_bytes()
    print(json.dumps({"path": str(output), "files": len(FILES),
                      "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
