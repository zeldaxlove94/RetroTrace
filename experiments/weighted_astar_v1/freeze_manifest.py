#!/usr/bin/env python
"""Freeze exact model and runtime hashes for Weighted A* expansion caches."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def freeze_path(path: Path) -> dict:
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_file():
        return {
            "path": str(path),
            "kind": "file",
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
    files = []
    for child in sorted(item for item in path.rglob("*") if item.is_file()):
        files.append(
            {
                "relative_path": child.relative_to(path).as_posix(),
                "bytes": child.stat().st_size,
                "sha256": file_sha256(child),
            }
        )
    payload = json.dumps(files, sort_keys=True, separators=(",", ":"))
    return {
        "path": str(path),
        "kind": "directory",
        "files": files,
        "bytes": sum(item["bytes"] for item in files),
        "sha256": hashlib.sha256(payload.encode()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--dgta-checkpoint", type=Path, required=True)
    parser.add_argument("--edit-adapter", type=Path, required=True)
    parser.add_argument("--product-adapter", type=Path, required=True)
    parser.add_argument("--reranker-checkpoint", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    repo = args.repo_root.resolve()
    runtime_relative = (
        "experiments/weighted_astar_v1/freeze_manifest.py",
        "experiments/weighted_astar_v1/single_step_expander.py",
        "experiments/weighted_astar_v1/weighted_astar.py",
        "experiments/weighted_astar_v1/run_weighted_astar.py",
        "experiments/weighted_astar_v1/syntheseus_adapter.py",
        "experiments/weighted_astar_v1/run_syntheseus_retrostar_smoke.py",
        "experiments/weighted_astar_v1/run_syntheseus_retrostar_pilot.py",
        "experiments/weighted_astar_v1/select_smoke_target.py",
        "prepare_dgta_predicted_completion.py",
        "prepare_dgta_retro_v2_sft.py",
        "train_dgta_retro_v1.py",
        "train_dgta_retro_v2_typed.py",
        "experiments/reranker_v1/build_reranker_features.py",
        "experiments/reranker_v1/generate_completion_candidates.py",
        "experiments/reranker_v1/train_candidate_reranker.py",
    )
    runtime = {}
    for relative in runtime_relative:
        path = repo / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        runtime[relative] = freeze_path(path)

    manifest = {
        "schema": "dgta-weighted-astar-model-manifest-v1",
        "assets": {
            "base_model": freeze_path(args.base_model),
            "dgta_checkpoint": freeze_path(args.dgta_checkpoint),
            "edit_adapter": freeze_path(args.edit_adapter),
            "product_adapter": freeze_path(args.product_adapter),
            "reranker_checkpoint": freeze_path(args.reranker_checkpoint),
        },
        "runtime": runtime,
    }
    stable = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    manifest["fingerprint"] = hashlib.sha256(stable.encode()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "fingerprint": manifest["fingerprint"],
                "assets": {
                    key: {"path": value["path"], "sha256": value["sha256"]}
                    for key, value in manifest["assets"].items()
                },
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
