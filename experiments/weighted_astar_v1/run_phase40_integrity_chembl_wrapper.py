#!/usr/bin/env python3
"""Validate the Phase-40 freeze before invoking the unchanged GPU runner."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

from phase40_integrity_chembl_protocol import (
    CLAIM, NUM_SHARDS, RECORDS, SMOKE_CLAIM, check_summary, read_json,
    run_paths, save_json, sha, validate,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze-manifest", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--role", choices=("smoke", "full"), default="full")
    parser.add_argument("--stop-after", type=int, default=0)
    args = parser.parse_args()
    if args.shard not in range(NUM_SHARDS) or args.stop_after < 0:
        raise RuntimeError("Invalid shard or stop-after")
    manifest = validate(args.freeze_manifest)
    paths = run_paths(args.freeze_manifest, manifest, args.shard, args.role)
    if not (paths["legacy_cache"] / manifest["namespaces"]["legacy"]).is_dir():
        raise RuntimeError("Missing frozen historical raw cache")
    argv = ["run_integrity_weighted_astar_pilot.py",
            "--targets", manifest["assets"]["targets"]["path"],
            "--stock", manifest["assets"]["stock"]["path"],
            "--manifest", manifest["assets"]["model_manifest"]["path"],
            "--cache-dir", str(paths["cache"]), "--legacy-cache-dir", str(paths["legacy_cache"]),
            "--output-dir", str(paths["output"]), "--device", "cuda:0", "--max-targets", str(RECORDS),
            "--claim-policy", SMOKE_CLAIM if args.role == "smoke" else CLAIM,
            "--num-shards", "1" if args.role == "smoke" else str(NUM_SHARDS),
            "--shard-index", "0" if args.role == "smoke" else str(args.shard)]
    if args.role == "smoke":
        argv += ["--target-id", manifest["smoke_target_id"]]
    if args.stop_after:
        argv += ["--stop-after", str(args.stop_after)]
    module = importlib.import_module("run_integrity_weighted_astar_pilot")
    previous = sys.argv
    try:
        sys.argv = argv
        module.main()
    finally:
        sys.argv = previous
    summary_path = paths["output"] / "summary.json"
    document = read_json(summary_path)
    if not args.stop_after:
        check_summary(args.freeze_manifest, manifest, document, args.shard, args.role)
    document["phase40_execution"] = {"freeze_sha256": sha(args.freeze_manifest),
                                      "role": args.role, "shard": args.shard,
                                      "legacy_actions_reused": False}
    save_json(summary_path, document)
    print(json.dumps({"phase40_wrapper": "PASS", "role": args.role,
                      "summary": str(summary_path), "sha256": sha(summary_path)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
