#!/usr/bin/env python3
"""Freeze an outcome-independent Confirmatory-100 subset for timing."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


DEFAULT_SOURCE_SHA256 = (
    "2e0bd9e0c8dcbbba55081e94b50667e064e07da886fa11107baa686764420e15"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json(path: Path, value: Any) -> None:
    atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    atomic_text(
        path,
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
    )


def selector_hash(row: dict[str, Any], salt: str) -> str:
    payload = "\t".join(
        (salt, str(row["target_id"]), str(row["product_smiles"]))
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--records", type=int, default=100)
    parser.add_argument("--num-shards", type=int, default=2)
    parser.add_argument("--salt", default="dgta-confirm100-cold-timing-v1")
    parser.add_argument("--expected-source-sha256", default=DEFAULT_SOURCE_SHA256)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.records <= 0 or args.num_shards <= 0:
        raise ValueError("--records and --num-shards must be positive")
    source_sha256 = sha256_file(args.source)
    if source_sha256 != args.expected_source_sha256:
        raise RuntimeError(
            f"Confirmatory target hash mismatch: {source_sha256} != "
            f"{args.expected_source_sha256}"
        )
    rows = [
        json.loads(line)
        for line in args.source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != 500:
        raise RuntimeError(f"Expected 500 frozen targets, found {len(rows)}")
    target_ids = [str(row.get("target_id")) for row in rows]
    if len(set(target_ids)) != len(target_ids):
        raise RuntimeError("Duplicate target IDs in frozen source")
    for row in rows:
        if not row.get("target_id") or not row.get("product_smiles"):
            raise RuntimeError("Every target requires target_id and product_smiles")

    ranked = sorted(rows, key=lambda row: selector_hash(row, args.salt))
    selected = ranked[: args.records]
    shards = [selected[index :: args.num_shards] for index in range(args.num_shards)]
    if sum(len(shard) for shard in shards) != len(selected):
        raise AssertionError("Shard construction lost records")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    targets_path = args.output_dir / "targets.jsonl"
    write_jsonl(targets_path, selected)
    shard_outputs = []
    for index, shard in enumerate(shards):
        path = args.output_dir / f"targets_shard_{index}_of_{args.num_shards}.jsonl"
        write_jsonl(path, shard)
        shard_outputs.append(
            {
                "shard_index": index,
                "records": len(shard),
                "path": str(path),
                "sha256": sha256_file(path),
                "target_ids": [str(row["target_id"]) for row in shard],
            }
        )

    manifest = {
        "schema": "dgta-confirm100-cold-timing-freeze-v1",
        "purpose": (
            "Application-level cold-start timing on a deterministic subset; "
            "selection does not use search outcomes."
        ),
        "source": {
            "path": str(args.source),
            "sha256": source_sha256,
            "records": len(rows),
        },
        "selection": {
            "method": "ascending SHA-256 of salt, target_id, and product_smiles",
            "salt": args.salt,
            "records": len(selected),
            "target_ids": [str(row["target_id"]) for row in selected],
        },
        "output": {
            "targets": {
                "path": str(targets_path),
                "sha256": sha256_file(targets_path),
                "records": len(selected),
            },
            "shards": shard_outputs,
        },
        "timing_scope": (
            "Search elapsed time excludes one-time model loading. Each method/shard "
            "starts with an empty isolated persistent cache; within-run memoization is allowed."
        ),
    }
    atomic_json(args.output_dir / "freeze_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
