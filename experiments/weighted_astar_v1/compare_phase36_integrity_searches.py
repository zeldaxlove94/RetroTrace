#!/usr/bin/env python3
"""Paired comparison of all Phase-36 integrity-corrected search methods."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def exact_mcnemar(a_only: int, b_only: int) -> float:
    discordant = a_only + b_only
    if discordant == 0:
        return 1.0
    lower = min(a_only, b_only)
    tail = sum(math.comb(discordant, value) for value in range(lower + 1)) / (2**discordant)
    return min(1.0, 2.0 * tail)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weighted", type=Path, required=True)
    parser.add_argument("--retrostar", type=Path, required=True)
    parser.add_argument("--mcts", type=Path, required=True)
    parser.add_argument("--meea", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    documents = {
        name: load_json(getattr(args, name))
        for name in ("weighted", "retrostar", "mcts", "meea")
    }
    if documents["weighted"].get("schema") != "dgta-phase36-integrity-confirmatory500-combined-v1":
        raise RuntimeError("Weighted summary schema mismatch")
    for name in ("retrostar", "mcts", "meea"):
        document = documents[name]
        if document.get("schema") != "dgta-phase36-integrity-baseline-combined-v1":
            raise RuntimeError(f"{name} summary schema mismatch")
        if document.get("method") != name:
            raise RuntimeError(f"{name} method mismatch")

    outcomes: dict[str, dict[str, dict[str, Any]]] = {}
    ordered_ids = []
    for name, document in documents.items():
        rows = document["targets"]
        ids = [str(row["target_id"]) for row in rows]
        if not ordered_ids:
            ordered_ids = ids
        elif ids != ordered_ids:
            raise RuntimeError(f"Target order mismatch for {name}")
        outcomes[name] = {str(row["target_id"]): row for row in rows}
    if len(ordered_ids) != 500:
        raise RuntimeError("Expected 500 paired targets")

    method_summaries = {}
    for name, document in documents.items():
        result = document["results"]
        successes = int(result["heavy_element_conserved_stock_connected_routes"])
        requests = int(result["logical_requests"]["total"])
        method_summaries[name] = {
            "successes": successes,
            "success_rate": successes / len(ordered_ids),
            "logical_requests": requests,
            "successes_per_1000_requests": 1000.0 * successes / requests,
        }

    pairwise = {}
    for comparator in ("retrostar", "mcts", "meea"):
        both = weighted_only = comparator_only = neither = 0
        for target_id in ordered_ids:
            weighted_success = bool(outcomes["weighted"][target_id]["success"])
            comparator_success = bool(outcomes[comparator][target_id]["success"])
            if weighted_success and comparator_success:
                both += 1
            elif weighted_success:
                weighted_only += 1
            elif comparator_success:
                comparator_only += 1
            else:
                neither += 1
        pairwise[f"weighted_vs_{comparator}"] = {
            "both_success": both,
            "weighted_only": weighted_only,
            "comparator_only": comparator_only,
            "neither_success": neither,
            "success_rate_difference_pp": 100.0
            * (
                method_summaries["weighted"]["success_rate"]
                - method_summaries[comparator]["success_rate"]
            ),
            "exact_mcnemar_p": exact_mcnemar(weighted_only, comparator_only),
            "request_difference_weighted_minus_comparator": (
                method_summaries["weighted"]["logical_requests"]
                - method_summaries[comparator]["logical_requests"]
            ),
        }

    result = {
        "schema": "dgta-phase36-integrity-search-paired-comparison-v1",
        "claim_policy": "PAIRED_INTEGRITY_CORRECTED_SEARCH_COMPARISON_ON_FIXED_CONFIRMATORY500",
        "records": len(ordered_ids),
        "source_hashes": {
            name: sha256_file(getattr(args, name)) for name in documents
        },
        "methods": method_summaries,
        "pairwise": pairwise,
        "interpretation": (
            "All methods share the same targets, stock, DGTA Dual-5+5 policy, "
            "heavy-element filter, nominal 100-request/300-second budget, and seed."
        ),
    }
    atomic_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
