"""Portable fresh-run launcher for the unchanged integrity-corrected search core.

This helper never labels an arbitrary target file as a published benchmark run.
Use the archived protocols and corresponding frozen inputs for that purpose.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--targets", type=Path, required=True)
    p.add_argument("--stock", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, default=ROOT / ".cache/filtered")
    p.add_argument("--legacy-cache-dir", type=Path, default=ROOT / ".cache/empty-legacy")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-targets", type=int, default=1)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.max_targets <= 0:
        p.error("--max-targets must be positive")
    command = [sys.executable, str(ROOT / "experiments/weighted_astar_v1/run_integrity_weighted_astar_pilot.py")]
    for key in ["targets", "stock", "manifest", "cache_dir", "legacy_cache_dir", "output_dir"]:
        command += ["--" + key.replace("_", "-"), str(getattr(args, key).resolve())]
    command += ["--claim-policy", "PHASE36_INTEGRITY_ENGINEERING_SMOKE_ONLY", "--device", args.device,
                "--max-targets", str(args.max_targets)]
    if args.dry_run:
        print(json.dumps({"argv": command, "new_generation": False, "claim": "engineering_smoke_only",
                          "fixed_protocol": {"request_limit": 100, "time_limit_seconds": 300, "seed": 42}}, indent=2))
        return
    for key in ["targets", "stock", "manifest"]:
        if not getattr(args, key).is_file():
            p.error(f"Missing {key}: {getattr(args, key)}")
    args.legacy_cache_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
