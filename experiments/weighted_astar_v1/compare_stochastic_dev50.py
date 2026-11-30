#!/usr/bin/env python3
"""Compare seed 7/42/2026 stability for dev50 MCTS and MEEA*-style."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from itertools import combinations
from pathlib import Path
from typing import Any


SCHEMA = "dgta-paroutes-dev50-stochastic-stability-v1"
CLAIM_POLICY = "DEVELOPMENT_ONLY_STOCHASTIC_STABILITY_AUDIT"
EXPECTED_TARGETS_SHA256 = "23645a4de842461de9f1962e2a9bde639ef5421d3b9cf6ca95926a209b412ba4"
EXPECTED_SEEDS = (7, 42, 2026)
EXPECTED_SEED42 = {
    "mcts": "0a05c275ea3b6716ca005d8673b2e047accee0e8673c62b86b57606567a8ace1",
    "meea": "81e41d75cc4c777dcacd673757286a55bca255a27d6ed847fa719bb1c398145e",
}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise RuntimeError(f"{label}: actual={actual!r}, expected={expected!r}")


def parse_seed_path(value: str) -> tuple[int, Path]:
    seed_text, separator, path_text = value.partition("=")
    if not separator:
        raise argparse.ArgumentTypeError("Expected SEED=PATH")
    try:
        seed = int(seed_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("SEED must be an integer") from exc
    return seed, Path(path_text)


def summarize_method(
    method: str,
    documents: dict[int, dict[str, Any]],
    target_ids: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    per_seed: dict[str, Any] = {}
    indexed: dict[int, dict[str, dict[str, Any]]] = {}
    success_sets: dict[int, set[str]] = {}
    for seed in EXPECTED_SEEDS:
        document = documents[seed]
        rows = list(document["targets"])
        require(f"{method} seed {seed} records", len(rows), 50)
        require(
            f"{method} seed {seed} target order",
            [str(row["target_id"]) for row in rows],
            target_ids,
        )
        require(f"{method} seed {seed} config seed", int(document["run_config"]["seed"]), seed)
        indexed[seed] = {str(row["target_id"]): row for row in rows}
        success = {
            str(row["target_id"])
            for row in rows
            if bool(row.get("stock_connected", row.get("success", False)))
        }
        success_sets[seed] = success
        request_key = "syntheseus_model_calls" if method == "mcts" else "expansion_requests"
        requests = [int(row[request_key]) for row in rows]
        elapsed = [float(row["elapsed_seconds"]) for row in rows]
        per_seed[str(seed)] = {
            "successes": len(success),
            "success_rate": len(success) / 50.0,
            "logical_requests": sum(requests),
            "mean_logical_requests": statistics.fmean(requests),
            "elapsed_seconds": sum(elapsed),
            "mean_elapsed_seconds": statistics.fmean(elapsed),
        }

    success_counts = [per_seed[str(seed)]["successes"] for seed in EXPECTED_SEEDS]
    request_counts = [per_seed[str(seed)]["logical_requests"] for seed in EXPECTED_SEEDS]
    pairwise = {}
    for first, second in combinations(EXPECTED_SEEDS, 2):
        first_set = success_sets[first]
        second_set = success_sets[second]
        pairwise[f"{first}_vs_{second}"] = {
            "both_success": len(first_set & second_set),
            "first_only": len(first_set - second_set),
            "second_only": len(second_set - first_set),
            "neither": 50 - len(first_set | second_set),
            "jaccard": len(first_set & second_set) / len(first_set | second_set),
        }

    per_target = []
    frequency = {str(value): 0 for value in range(4)}
    for target_id in target_ids:
        outcomes = {
            str(seed): bool(
                indexed[seed][target_id].get(
                    "stock_connected", indexed[seed][target_id].get("success", False)
                )
            )
            for seed in EXPECTED_SEEDS
        }
        count = sum(outcomes.values())
        frequency[str(count)] += 1
        per_target.append(
            {"target_id": target_id, "method": method, "success_by_seed": outcomes, "success_count": count}
        )
    summary = {
        "per_seed": per_seed,
        "across_seed_successes": {
            "mean": statistics.fmean(success_counts),
            "sample_sd": statistics.stdev(success_counts),
            "min": min(success_counts),
            "max": max(success_counts),
        },
        "across_seed_logical_requests": {
            "mean": statistics.fmean(request_counts),
            "sample_sd": statistics.stdev(request_counts),
            "min": min(request_counts),
            "max": max(request_counts),
        },
        "target_success_frequency_across_3_seeds": frequency,
        "pairwise_seed_success_overlap": pairwise,
    }
    return summary, per_target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--mcts-summary", type=parse_seed_path, action="append", required=True)
    parser.add_argument("--meea-summary", type=parse_seed_path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    require("dev target SHA256", file_hash(args.targets), EXPECTED_TARGETS_SHA256)
    targets = load_jsonl(args.targets)
    require("dev target records", len(targets), 50)
    target_ids = [str(row["target_id"]) for row in targets]
    require("unique dev target IDs", len(set(target_ids)), 50)

    sources = {"mcts": dict(args.mcts_summary), "meea": dict(args.meea_summary)}
    for method in sources:
        require(f"{method} seeds", set(sources[method]), set(EXPECTED_SEEDS))
        for seed, path in sources[method].items():
            if not path.is_file():
                raise FileNotFoundError(path)
            if seed == 42:
                require(f"{method} seed42 SHA256", file_hash(path), EXPECTED_SEED42[method])

    documents: dict[str, dict[int, dict[str, Any]]] = {"mcts": {}, "meea": {}}
    for method, seed_paths in sources.items():
        for seed, path in seed_paths.items():
            document = load_json(path)
            allowed_schema = (
                {"dgta-syntheseus-mcts-dev50-combined-v1", "dgta-syntheseus-mcts-dev50-stochastic-seed-v1"}
                if method == "mcts"
                else {"dgta-meea-shared-heuristic-dev50-combined-v1", "dgta-meea-shared-heuristic-dev50-stochastic-seed-v1"}
            )
            if document.get("schema") not in allowed_schema:
                raise RuntimeError(f"Unexpected {method} schema for seed {seed}: {document.get('schema')}")
            require(f"{method} seed {seed} target hash", document["sources"]["targets"]["sha256"], EXPECTED_TARGETS_SHA256)
            documents[method][seed] = document

    summaries = {}
    per_target = []
    for method in ("mcts", "meea"):
        summaries[method], rows = summarize_method(method, documents[method], target_ids)
        per_target.extend(rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    details_path = args.output_dir / "per_target_seed_stability.jsonl"
    with details_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in per_target:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    output = {
        "schema": SCHEMA,
        "claim_policy": CLAIM_POLICY,
        "records": 50,
        "seeds": list(EXPECTED_SEEDS),
        "scope": "Development-set stability audit only; no hyperparameter selection and no replacement of Confirmatory-500 results.",
        "sources": {
            "targets": {"path": str(args.targets), "sha256": file_hash(args.targets)},
            **{
                method: {
                    str(seed): {"path": str(path), "sha256": file_hash(path)}
                    for seed, path in seed_paths.items()
                }
                for method, seed_paths in sources.items()
            },
        },
        "methods": summaries,
        "outputs": {
            "per_target_jsonl": {"path": str(details_path), "sha256": file_hash(details_path)}
        },
    }
    output_path = args.output_dir / "summary.json"
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
