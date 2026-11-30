#!/usr/bin/env python3
"""Build an idempotent read-only union of historical raw expansion caches."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from phase37_integrity_fallback_protocol import fallback_config


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def raw_semantic_sha256(path: Path) -> str:
    """Hash only the legacy payload that may influence rebuilt filtered actions."""

    value = json.loads(path.read_text(encoding="utf-8"))
    payload = {
        key: value.get(key)
        for key in (
            "canonical_product",
            "mapped_product",
            "manifest_fingerprint",
            "cache_namespace",
            "generation_config",
            "dgta",
            "branch_candidates",
            "label_policy",
        )
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, choices=(2, 3), required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, action="append", default=[])
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = json.loads(args.model_manifest.read_text(encoding="utf-8"))
    fingerprint = model.get("fingerprint")
    if not isinstance(fingerprint, str):
        raise RuntimeError("Model manifest lacks fingerprint")
    namespace = fallback_config(args.stage, fingerprint)["legacy_cache_namespace"]
    destination_namespace = args.output_root / namespace
    destination_namespace.mkdir(parents=True, exist_ok=True)

    unique: dict[str, dict[str, str]] = {}
    blocked: set[str] = set()
    source_records = []
    linked = copied = existing = duplicates = semantic_equivalents = raw_conflicts = 0
    conflict_examples: list[dict[str, str]] = []
    for root in args.source_root:
        source_namespace = root / namespace
        record = {
            "root": str(root),
            "namespace_path": str(source_namespace),
            "available": source_namespace.is_dir(),
            "json_files": 0,
        }
        if not source_namespace.is_dir():
            source_records.append(record)
            continue
        files = sorted(source_namespace.rglob("*.json"))
        record["json_files"] = len(files)
        for source in files:
            relative = source.relative_to(source_namespace).as_posix()
            if relative in blocked:
                continue
            digest = sha256_file(source)
            semantic_digest = raw_semantic_sha256(source)
            previous = unique.get(relative)
            if previous is not None:
                if previous["sha256"] == digest:
                    duplicates += 1
                    continue
                if previous["raw_semantic_sha256"] == semantic_digest:
                    semantic_equivalents += 1
                    continue
                raw_conflicts += 1
                destination = destination_namespace / Path(relative)
                if destination.exists():
                    destination.unlink()
                if len(conflict_examples) < 20:
                    conflict_examples.append(
                        {
                            "relative_path": relative,
                            "first_source": previous["source"],
                            "conflicting_source": str(source),
                        }
                    )
                del unique[relative]
                blocked.add(relative)
                continue
            unique[relative] = {
                "sha256": digest,
                "raw_semantic_sha256": semantic_digest,
                "source": str(source),
            }
            destination = destination_namespace / Path(relative)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                if sha256_file(destination) != digest:
                    raise RuntimeError(f"Existing union entry differs: {destination}")
                existing += 1
                continue
            try:
                os.link(source, destination)
                linked += 1
            except OSError:
                shutil.copy2(source, destination)
                copied += 1
        source_records.append(record)

    tree = hashlib.sha256()
    for relative in sorted(unique):
        tree.update(relative.encode("utf-8"))
        tree.update(b"\0")
        tree.update(unique[relative]["sha256"].encode("ascii"))
        tree.update(b"\n")
    result = {
        "schema": "dgta-phase39-legacy-raw-cache-union-v1",
        "stage": args.stage,
        "model_manifest": {
            "path": str(args.model_manifest),
            "sha256": sha256_file(args.model_manifest),
            "fingerprint": fingerprint,
        },
        "legacy_cache_namespace": namespace,
        "sources": source_records,
        "output_root": str(args.output_root),
        "output_namespace": str(destination_namespace),
        "unique_json_files": len(unique),
        "duplicate_identical_entries": duplicates,
        "duplicate_raw_semantic_equivalent_entries": semantic_equivalents,
        "raw_semantic_conflicts_omitted": raw_conflicts,
        "raw_semantic_conflict_examples": conflict_examples,
        "hardlinked_entries": linked,
        "copied_entries": copied,
        "preexisting_verified_entries": existing,
        "tree_sha256": tree.hexdigest(),
        "policy": (
            "The union supplies raw branch candidates only. Ranked legacy actions are "
            "never reused; every action is rebuilt after integrity filtering. Byte-different "
            "entries with identical raw semantic payloads are deduplicated. Entries with "
            "different raw semantic payloads are omitted and regenerated during Phase 39."
        ),
    }
    atomic_json(args.output_manifest, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
