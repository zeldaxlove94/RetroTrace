#!/usr/bin/env python3
"""Package only the CPU post-processing source files; no checkpoints or data."""
import hashlib
import json
import zipfile
from pathlib import Path

FILES = ("analyze_phase42_existing_routes.py", "phase42_route_tree_helpers.py",
         "smoke_test_phase42_existing_routes.py", "run_phase42_existing_route_analysis.sh",
         "PHASE42_EXISTING_ROUTE_ANALYSIS_README.md")


def main():
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    output = root / "weighted_astar_v1_phase42_existing_route_analysis_v1.zip"
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            path = here / name
            archive.writestr(path.relative_to(root).as_posix(), path.read_bytes().replace(b"\r\n", b"\n"))
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == {f"experiments/weighted_astar_v1/{name}" for name in FILES}
        for name in FILES:
            assert archive.read(f"experiments/weighted_astar_v1/{name}") == (here / name).read_bytes().replace(b"\r\n", b"\n")
    print(json.dumps({"path": str(output), "files": len(FILES), "bytes": output.stat().st_size,
                      "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
