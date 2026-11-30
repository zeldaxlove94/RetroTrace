#!/usr/bin/env python3
"""Post-hoc route-quality audit for the fixed Phase-19 Confirmatory-500.

PaRoutes reference reaction nodes contain reaction templates/SMARTS, while the
DGTA planners persist complete product and precursor molecules without a
template identifier.  This script therefore never reports the official
reaction-template Top-k metric.  It compares the first stock-connected route
at the molecule-tree level and reports route shape, leaf overlap, molecule
overlap, reaction-step overlap, and exact molecule-tree recovery.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any, Iterable

from rdkit import Chem


SCHEMA = "dgta-paroutes-confirm500-route-quality-v1"
CLAIM_POLICY = "POST_HOC_ROUTE_QUALITY_ON_FIXED_CONFIRMATORY500"
EXPECTED_REFERENCE_MD5 = "1da36cbada13175668c66546db6fd952"
EXPECTED_TARGETS_SHA256 = "2e0bd9e0c8dcbbba55081e94b50667e064e07da886fa11107baa686764420e15"
EXPECTED_STOCK_SHA256 = "199ec2d9fad0638c3ae53f2ea091dcd6bf9207a938b12ae1aa9429c37dd097af"
EXPECTED_CASCADE_SHA256 = "02182d44a7ece6047a9c93a71ee46937b94abef0005021cf9bc4ed456de6717e"
METHODS = (
    "mcts_first_solution",
    "meea_shared_heuristic",
    "simplified_weighted_astar_stage1",
    "simplified_three_stage_cascade",
)


def file_hash(path: Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def canonical_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError(f"Invalid molecule SMILES: {smiles!r}")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def target_id(detail: dict[str, Any]) -> str:
    target = detail.get("target", {})
    if isinstance(target, dict) and target.get("target_id") is not None:
        return str(target["target_id"])
    raise ValueError("Target detail has no target.target_id")


def index_details(root: Path) -> dict[str, Path]:
    if not root.is_dir():
        raise FileNotFoundError(root)
    indexed: dict[str, Path] = {}
    for path in sorted(root.rglob("paroutes-n5-*.json")):
        detail = load_json(path)
        if not isinstance(detail, dict) or "result" not in detail:
            continue
        this_id = target_id(detail)
        if this_id in indexed:
            raise RuntimeError(
                f"Duplicate target detail in {root}: {this_id}: "
                f"{indexed[this_id]} and {path}"
            )
        indexed[this_id] = path
    return indexed


def actions_from_detail(detail: dict[str, Any], kind: str) -> list[dict[str, Any]] | None:
    result = detail["result"]
    if kind in {"weighted", "meea"}:
        if not bool(result.get("success", False)):
            return None
        actions = []
        for row in result.get("route", []):
            actions.append(
                {
                    "product": canonical_smiles(row["product"]),
                    "reactants": sorted(
                        canonical_smiles(value) for value in row["precursors"]
                    ),
                }
            )
        return actions
    if kind in {"mcts", "retrostar"}:
        route = result.get("first_route") or {}
        if not bool(result.get("success", False)) or not bool(
            route.get("all_terminal_molecules_in_stock", False)
        ):
            return None
        actions = []
        for row in route.get("reactions", []):
            actions.append(
                {
                    "product": canonical_smiles(row["product"]),
                    "reactants": sorted(
                        canonical_smiles(value) for value in row["reactants"]
                    ),
                }
            )
        return actions
    raise ValueError(f"Unsupported detail kind: {kind}")


def partition_identity_actions(
    actions: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate exact canonical identity edges from chemical route edges.

    Syntheseus route exports can contain an edge whose sole reactant is the
    product itself. Such an edge is a graph self-loop rather than a finite
    retrosynthetic step: retaining it makes rooted-tree reconstruction
    impossible and counting it would inflate route length. Keep it visible
    in the audit, but exclude it from molecule-tree metrics.
    """

    retained: list[dict[str, Any]] = []
    ignored: list[dict[str, Any]] = []
    for action in actions:
        normalized = {
            "product": canonical_smiles(action["product"]),
            "reactants": sorted(
                canonical_smiles(value) for value in action["reactants"]
            ),
        }
        if normalized["reactants"] == [normalized["product"]]:
            ignored.append(normalized)
        else:
            retained.append(normalized)
    return retained, ignored


def build_tree(
    root_smiles: str,
    actions: list[dict[str, Any]],
    stock: set[str],
    replay_mode: str = "ordered_and_state",
) -> dict[str, Any]:
    root = canonical_smiles(root_smiles)
    normalized_actions = [
        {
            "product": canonical_smiles(action["product"]),
            "reactants": [canonical_smiles(value) for value in action["reactants"]],
        }
        for action in actions
    ]
    if replay_mode == "unordered_reaction_edges":
        return build_tree_from_unordered_edges(
            root, normalized_actions, stock, expand_all_matching=False
        )
    if replay_mode == "unordered_molset_edges":
        return build_tree_from_unordered_edges(
            root, normalized_actions, stock, expand_all_matching=True
        )
    if replay_mode != "ordered_and_state":
        raise ValueError(f"Unsupported replay mode: {replay_mode}")
    tree: dict[str, Any] = {
        "type": "mol",
        "smiles": root,
        "in_stock": root in stock,
        "lineage": [root],
    }
    frontier: list[dict[str, Any]] = [] if root in stock else [tree]

    # Replay the ordered AND-state action sequence. A molecule may be solved,
    # later reintroduced by another branch, and then solved with a different
    # action. A global product->reaction dictionary would lose this valid
    # occurrence-specific history. When identical unresolved occurrences are
    # simultaneously present, AND-state set semantics expand all of them with
    # the same selected action.
    for action_index, action in enumerate(normalized_actions):
        product = action["product"]
        reactants = action["reactants"]
        matching = [node for node in frontier if node["smiles"] == product]
        if not matching:
            raise RuntimeError(
                f"Route action {action_index} expands a molecule absent from the "
                f"current frontier: {product}"
            )
        matching_ids = {id(node) for node in matching}
        frontier = [node for node in frontier if id(node) not in matching_ids]
        for node in matching:
            lineage = frozenset(node["lineage"])
            if any(value in lineage for value in reactants):
                raise RuntimeError(
                    f"Cycle while replaying route action {action_index}: {product}"
                )
            children = [
                {
                    "type": "mol",
                    "smiles": value,
                    "in_stock": value in stock,
                    "lineage": [*node["lineage"], value],
                }
                for value in reactants
            ]
            node["in_stock"] = False
            node["children"] = [
                {
                    "type": "reaction",
                    # This is a full-molecule retrosynthetic edge, not the
                    # PaRoutes reference reaction-template SMARTS.
                    "smiles": f"{product}>>{'.'.join(reactants)}",
                    "children": children,
                }
            ]
            frontier.extend(child for child in children if not child["in_stock"])

    if frontier:
        unresolved = sorted({node["smiles"] for node in frontier})
        raise RuntimeError(f"Successful route replay leaves unresolved molecules: {unresolved}")

    def strip_internal(node: dict[str, Any]) -> None:
        node.pop("lineage", None)
        for child in node.get("children", []):
            strip_internal(child)

    strip_internal(tree)
    return tree


def build_tree_from_unordered_edges(
    root: str,
    actions: list[dict[str, Any]],
    stock: set[str],
    expand_all_matching: bool,
) -> dict[str, Any]:
    """Reconstruct a Syntheseus route whose serialized edges are unordered.

    Retro*-0 edges expand one molecule occurrence. MolSetMCTS actions operate
    on a set of unresolved species, so one edge expands every currently
    represented occurrence of the selected canonical molecule.
    """

    nodes: dict[int, dict[str, Any]] = {
        0: {
            "smiles": root,
            "lineage": (root,),
            "action_index": None,
            "children": (),
        }
    }
    frontier = () if root in stock else (0,)
    remaining = tuple(range(len(actions)))
    failed: set[tuple[Any, ...]] = set()
    attempts = 0

    def state_key(
        current_nodes: dict[int, dict[str, Any]],
        current_frontier: tuple[int, ...],
        current_remaining: tuple[int, ...],
    ) -> tuple[Any, ...]:
        frontier_key = tuple(
            sorted(
                (
                    current_nodes[node_id]["smiles"],
                    current_nodes[node_id]["lineage"],
                )
                for node_id in current_frontier
            )
        )
        action_key = tuple(
            sorted(
                (
                    actions[index]["product"],
                    tuple(actions[index]["reactants"]),
                )
                for index in current_remaining
            )
        )
        return frontier_key, action_key

    def solve(
        current_nodes: dict[int, dict[str, Any]],
        current_frontier: tuple[int, ...],
        current_remaining: tuple[int, ...],
        next_id: int,
    ) -> dict[int, dict[str, Any]] | None:
        nonlocal attempts
        attempts += 1
        if attempts > 200000:
            raise RuntimeError("Unordered route-edge reconstruction exceeded 200,000 states")
        if not current_remaining:
            return current_nodes if not current_frontier else None
        if not current_frontier:
            return None
        key = state_key(current_nodes, current_frontier, current_remaining)
        if key in failed:
            return None

        candidate_rows = []
        if expand_all_matching:
            product_groups: dict[str, list[int]] = {}
            for node_id in current_frontier:
                product_groups.setdefault(current_nodes[node_id]["smiles"], []).append(node_id)
            for product, node_ids in product_groups.items():
                candidates = [
                    index
                    for index in current_remaining
                    if actions[index]["product"] == product
                ]
                if not candidates:
                    failed.add(key)
                    return None
                candidate_rows.append((len(candidates), tuple(node_ids), candidates))
        else:
            for node_id in current_frontier:
                product = current_nodes[node_id]["smiles"]
                candidates = [
                    index
                    for index in current_remaining
                    if actions[index]["product"] == product
                ]
                if not candidates:
                    failed.add(key)
                    return None
                candidate_rows.append((len(candidates), (node_id,), candidates))
        _, node_ids, candidates = min(candidate_rows, key=lambda item: (item[0], item[1]))
        seen_actions: set[tuple[str, tuple[str, ...]]] = set()
        for action_index in candidates:
            action = actions[action_index]
            signature = (action["product"], tuple(action["reactants"]))
            if signature in seen_actions:
                continue
            seen_actions.add(signature)
            if any(
                value in frozenset(current_nodes[node_id]["lineage"])
                for node_id in node_ids
                for value in action["reactants"]
            ):
                continue
            new_nodes = dict(current_nodes)
            selected_ids = set(node_ids)
            new_frontier = [
                value for value in current_frontier if value not in selected_ids
            ]
            cursor = next_id
            for node_id in node_ids:
                node = current_nodes[node_id]
                child_ids = tuple(
                    range(cursor, cursor + len(action["reactants"]))
                )
                cursor += len(child_ids)
                new_nodes[node_id] = {
                    **node,
                    "action_index": action_index,
                    "children": child_ids,
                }
                for child_id, smiles in zip(child_ids, action["reactants"]):
                    new_nodes[child_id] = {
                        "smiles": smiles,
                        "lineage": (*node["lineage"], smiles),
                        "action_index": None,
                        "children": (),
                    }
                    if smiles not in stock:
                        new_frontier.append(child_id)
            solved = solve(
                new_nodes,
                tuple(new_frontier),
                tuple(index for index in current_remaining if index != action_index),
                cursor,
            )
            if solved is not None:
                return solved
        failed.add(key)
        return None

    solved_nodes = solve(nodes, frontier, remaining, 1)
    if solved_nodes is None:
        products = sorted(action["product"] for action in actions)
        raise RuntimeError(
            "Could not topologically assign unordered reaction edges to the route "
            f"frontier; root={root}, products={products}"
        )

    def render(node_id: int) -> dict[str, Any]:
        node = solved_nodes[node_id]
        output: dict[str, Any] = {
            "type": "mol",
            "smiles": node["smiles"],
            "in_stock": node["smiles"] in stock,
        }
        if node["action_index"] is not None:
            action = actions[node["action_index"]]
            children = [render(child_id) for child_id in node["children"]]
            output["in_stock"] = False
            output["children"] = [
                {
                    "type": "reaction",
                    "smiles": f"{action['product']}>>{'.'.join(action['reactants'])}",
                    "children": children,
                }
            ]
        return output

    return render(0)


def canonicalize_reference(node: dict[str, Any]) -> dict[str, Any]:
    if node.get("type") == "mol":
        output = {
            "type": "mol",
            "smiles": canonical_smiles(node["smiles"]),
            "in_stock": bool(node.get("in_stock", not node.get("children"))),
        }
    else:
        output = {"type": "reaction", "smiles": str(node.get("smiles", ""))}
    if node.get("children"):
        output["children"] = [canonicalize_reference(child) for child in node["children"]]
    return output


def tree_stats(tree: dict[str, Any]) -> dict[str, Any]:
    molecules: set[str] = set()
    leaves: set[str] = set()
    reactions: set[tuple[str, tuple[str, ...]]] = set()
    reaction_count = 0
    lrr = 0

    def visit_mol(node: dict[str, Any], depth: int) -> None:
        nonlocal reaction_count, lrr
        product = canonical_smiles(node["smiles"])
        molecules.add(product)
        reaction_children = [
            child for child in node.get("children", []) if child.get("type") == "reaction"
        ]
        if not reaction_children:
            leaves.add(product)
            lrr = max(lrr, depth)
            return
        if len(reaction_children) != 1:
            raise RuntimeError(f"Expected zero or one reaction child for {product}")
        reaction = reaction_children[0]
        precursors = [
            child for child in reaction.get("children", []) if child.get("type") == "mol"
        ]
        precursor_smiles = tuple(sorted(canonical_smiles(child["smiles"]) for child in precursors))
        reactions.add((product, precursor_smiles))
        reaction_count += 1
        for child in precursors:
            visit_mol(child, depth + 1)

    visit_mol(tree, 0)

    def fingerprint(node: dict[str, Any]) -> str:
        product = canonical_smiles(node["smiles"])
        reaction_children = [
            child for child in node.get("children", []) if child.get("type") == "reaction"
        ]
        if not reaction_children:
            return product
        children = [
            child for child in reaction_children[0].get("children", []) if child.get("type") == "mol"
        ]
        return product + "(" + ",".join(sorted(fingerprint(child) for child in children)) + ")"

    return {
        "molecules": molecules,
        "leaves": leaves,
        "reactions": reactions,
        "reaction_count": reaction_count,
        "lrr": lrr,
        "nleaves": len(leaves),
        "fingerprint": fingerprint(tree),
    }


def dice(first: set[Any], second: set[Any]) -> float:
    denominator = len(first) + len(second)
    return 1.0 if denominator == 0 else 2.0 * len(first & second) / denominator


def mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return statistics.fmean(values) if values else None


def bootstrap_mean_ci(values: list[float], seed: int = 42, samples: int = 10000) -> dict[str, float] | None:
    if not values:
        return None
    rng = random.Random(seed)
    estimates = sorted(
        statistics.fmean(values[rng.randrange(len(values))] for _ in values)
        for _ in range(samples)
    )
    return {
        "mean": statistics.fmean(values),
        "low": estimates[int(0.025 * samples)],
        "high": estimates[min(samples - 1, int(0.975 * samples))],
        "samples": samples,
    }


def summarize(rows: list[dict[str, Any]], method: str) -> dict[str, Any]:
    selected = [row["methods"][method] for row in rows]
    successes = [row for row in selected if row["success"]]
    exact = sum(bool(row.get("molecule_tree_exact")) for row in successes)
    length_relation = {
        relation: sum(row.get("reaction_count_relation") == relation for row in successes)
        for relation in ("shorter", "equal", "longer")
    }
    identity_counts = [
        int(row.get("ignored_identity_action_count", 0)) for row in successes
    ]
    return {
        "records": len(selected),
        "successes": len(successes),
        "success_rate": len(successes) / len(selected),
        "route_export_coverage": sum(row.get("route_exported", False) for row in selected),
        "molecule_tree_exact": {
            "count": exact,
            "rate_all_targets": exact / len(selected),
            "rate_successful_routes": exact / len(successes) if successes else None,
            "definition": "Exact rooted molecule tree after canonicalization; reaction-template identity ignored.",
        },
        "means_on_successful_routes": {
            key: mean(float(row[key]) for row in successes)
            for key in (
                "search_action_count",
                "reaction_count",
                "lrr",
                "nleaves",
                "leaf_dice",
                "molecule_dice",
                "reaction_step_dice",
                "reaction_count_minus_reference",
                "lrr_minus_reference",
            )
        },
        "reaction_count_relation_to_reference": length_relation,
        "identity_self_loop_audit": {
            "routes_affected": sum(count > 0 for count in identity_counts),
            "ignored_edges": sum(identity_counts),
            "maximum_per_route": max(identity_counts, default=0),
        },
    }


def pairwise_quality(rows: list[dict[str, Any]], first: str, second: str) -> dict[str, Any]:
    common = [
        row for row in rows
        if row["methods"][first]["success"] and row["methods"][second]["success"]
    ]
    metrics = ("reaction_count", "lrr", "nleaves", "leaf_dice", "molecule_dice", "reaction_step_dice")
    return {
        "first": first,
        "second": second,
        "common_successes": len(common),
        "difference_first_minus_second": {
            metric: bootstrap_mean_ci(
                [
                    float(row["methods"][first][metric])
                    - float(row["methods"][second][metric])
                    for row in common
                ]
            )
            for metric in metrics
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--stock", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-reference-md5", default=EXPECTED_REFERENCE_MD5)
    parser.add_argument("--expected-targets-sha256", default=EXPECTED_TARGETS_SHA256)
    parser.add_argument("--expected-stock-sha256", default=EXPECTED_STOCK_SHA256)
    parser.add_argument("--expected-cascade-sha256", default=EXPECTED_CASCADE_SHA256)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for path in (args.targets, args.stock, args.references):
        if not path.is_file():
            raise FileNotFoundError(path)
    reference_md5 = file_hash(args.references, "md5")
    if reference_md5 != args.expected_reference_md5.lower():
        raise RuntimeError(
            f"Reference MD5 mismatch: actual={reference_md5}, expected={args.expected_reference_md5.lower()}"
        )
    targets_sha256 = file_hash(args.targets)
    stock_sha256 = file_hash(args.stock)
    if targets_sha256 != args.expected_targets_sha256.lower():
        raise RuntimeError(
            f"Target SHA-256 mismatch: actual={targets_sha256}, expected={args.expected_targets_sha256.lower()}"
        )
    if stock_sha256 != args.expected_stock_sha256.lower():
        raise RuntimeError(
            f"Stock SHA-256 mismatch: actual={stock_sha256}, expected={args.expected_stock_sha256.lower()}"
        )

    targets = load_jsonl(args.targets)
    if len(targets) != 500:
        raise RuntimeError(f"Expected 500 targets, found {len(targets)}")
    stock = {
        canonical_smiles(line.strip())
        for line in args.stock.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    references = load_json(args.references)
    if len(references) != 10000:
        raise RuntimeError(f"Expected 10,000 PaRoutes references, found {len(references)}")

    roots = {
        "weighted": args.base_dir / "simplified_generator_balanced" / "raw_runner" / "targets",
        "mcts": args.base_dir / "mcts_first_solution_v1",
        "meea": args.base_dir / "meea_shared_v1",
        "stage2": args.base_dir / "simplified_cascade_v1" / "retrostar_global",
        "stage3": args.base_dir / "simplified_cascade_v1" / "retrostar_branch_conditional",
    }
    details = {name: index_details(path) for name, path in roots.items()}
    cascade_path = args.base_dir / "simplified_cascade_v1" / "comparison.json"
    cascade_sha256 = file_hash(cascade_path)
    if cascade_sha256 != args.expected_cascade_sha256.lower():
        raise RuntimeError(
            f"Cascade comparison SHA-256 mismatch: actual={cascade_sha256}, "
            f"expected={args.expected_cascade_sha256.lower()}"
        )
    cascade = load_json(cascade_path)
    cascade_rows = {str(row["target_id"]): row for row in cascade["targets"]}

    rows: list[dict[str, Any]] = []
    route_exports: dict[str, list[list[dict[str, Any]]]] = {method: [] for method in METHODS}
    for target in targets:
        this_id = str(target["target_id"])
        source_index = int(target["source_index"])
        product = canonical_smiles(target["product_smiles"])
        reference = canonicalize_reference(references[source_index])
        if canonical_smiles(reference["smiles"]) != product:
            raise RuntimeError(f"Reference root mismatch for {this_id} at index {source_index}")
        reference_stats = tree_stats(reference)

        method_sources: dict[str, tuple[str, Path] | None] = {
            "simplified_weighted_astar_stage1": (
                "weighted", details["weighted"][this_id]
            ),
            "mcts_first_solution": ("mcts", details["mcts"][this_id]),
            "meea_shared_heuristic": ("meea", details["meea"][this_id]),
        }
        selected_stage = cascade_rows[this_id]["simplified_generator_balanced"]["selected_stage"]
        if selected_stage == 1:
            method_sources["simplified_three_stage_cascade"] = (
                "weighted", details["weighted"][this_id]
            )
        elif selected_stage == 2:
            method_sources["simplified_three_stage_cascade"] = (
                "retrostar", details["stage2"][this_id]
            )
        elif selected_stage == 3:
            method_sources["simplified_three_stage_cascade"] = (
                "retrostar", details["stage3"][this_id]
            )
        else:
            method_sources["simplified_three_stage_cascade"] = None

        row: dict[str, Any] = {
            "target_id": this_id,
            "source_index": source_index,
            "product_smiles": product,
            "reference": {
                "reaction_count": reference_stats["reaction_count"],
                "lrr": reference_stats["lrr"],
                "nleaves": reference_stats["nleaves"],
            },
            "methods": {},
        }
        for method in METHODS:
            source = method_sources[method]
            if source is None:
                row["methods"][method] = {"success": False, "route_exported": False}
                route_exports[method].append([])
                continue
            kind, detail_path = source
            detail = load_json(detail_path)
            detail_sha256 = file_hash(detail_path)
            raw_actions = actions_from_detail(detail, kind)
            if raw_actions is None:
                row["methods"][method] = {
                    "success": False,
                    "route_exported": False,
                    "source_detail": str(detail_path),
                    "source_detail_sha256": detail_sha256,
                }
                route_exports[method].append([])
                continue
            actions, ignored_identity_actions = partition_identity_actions(raw_actions)
            replay_mode = {
                "weighted": "ordered_and_state",
                "meea": "ordered_and_state",
                "mcts": "unordered_molset_edges",
                "retrostar": "unordered_reaction_edges",
            }[kind]
            try:
                tree = build_tree(product, actions, stock, replay_mode=replay_mode)
            except RuntimeError as exc:
                raise RuntimeError(
                    f"Route reconstruction failed for method={method}, "
                    f"target={this_id}, source={detail_path}, mode={replay_mode}: {exc}"
                ) from exc
            predicted = tree_stats(tree)
            if not predicted["leaves"].issubset(stock):
                raise RuntimeError(f"Non-stock route leaf for {method}, {this_id}")
            relation = (
                "shorter" if predicted["reaction_count"] < reference_stats["reaction_count"]
                else "longer" if predicted["reaction_count"] > reference_stats["reaction_count"]
                else "equal"
            )
            row["methods"][method] = {
                "success": True,
                "route_exported": True,
                "source_detail": str(detail_path),
                "source_detail_sha256": detail_sha256,
                "search_action_count": len(raw_actions),
                "reconstructed_action_count": len(actions),
                "ignored_identity_action_count": len(ignored_identity_actions),
                "reaction_count": predicted["reaction_count"],
                "lrr": predicted["lrr"],
                "nleaves": predicted["nleaves"],
                "leaf_dice": dice(predicted["leaves"], reference_stats["leaves"]),
                "molecule_dice": dice(predicted["molecules"], reference_stats["molecules"]),
                "reaction_step_dice": dice(predicted["reactions"], reference_stats["reactions"]),
                "molecule_tree_exact": predicted["fingerprint"] == reference_stats["fingerprint"],
                "reaction_count_minus_reference": predicted["reaction_count"] - reference_stats["reaction_count"],
                "lrr_minus_reference": predicted["lrr"] - reference_stats["lrr"],
                "reaction_count_relation": relation,
            }
            route_exports[method].append([tree])
        rows.append(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    details_path = args.output_dir / "per_target_route_quality.jsonl"
    with details_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    csv_path = args.output_dir / "per_target_route_quality.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        fieldnames = ["target_id", "source_index", "method", "success", "search_action_count", "reconstructed_action_count", "ignored_identity_action_count", "reaction_count", "lrr", "nleaves", "leaf_dice", "molecule_dice", "reaction_step_dice", "molecule_tree_exact", "reaction_count_minus_reference", "lrr_minus_reference"]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            for method in METHODS:
                result = row["methods"][method]
                writer.writerow({
                    "target_id": row["target_id"],
                    "source_index": row["source_index"],
                    "method": method,
                    **{key: result.get(key) for key in fieldnames[3:]},
                })

    route_files = {}
    for method, routes in route_exports.items():
        path = args.output_dir / f"routes_{method}.json"
        path.write_text(json.dumps(routes, ensure_ascii=False), encoding="utf-8")
        route_files[method] = {"path": str(path), "sha256": file_hash(path)}

    method_summaries = {method: summarize(rows, method) for method in METHODS}
    expected_successes = {
        "mcts_first_solution": 290,
        "meea_shared_heuristic": 356,
        "simplified_weighted_astar_stage1": 398,
        "simplified_three_stage_cascade": 444,
    }
    actual_successes = {
        method: int(method_summaries[method]["successes"]) for method in METHODS
    }
    if actual_successes != expected_successes:
        raise RuntimeError(
            f"Frozen success totals mismatch: actual={actual_successes}, expected={expected_successes}"
        )
    detail_fingerprints = {}
    for method in METHODS:
        payload = [
            [row["target_id"], row["methods"][method].get("source_detail_sha256")]
            for row in rows
        ]
        detail_fingerprints[method] = hashlib.sha256(
            json.dumps(payload, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    summary = {
        "schema": SCHEMA,
        "claim_policy": CLAIM_POLICY,
        "records": len(rows),
        "metric_scope": {
            "official_paroutes": "Solved-target status, LRR, leaf count, and leaf overlap follow PaRoutes concepts.",
            "supplementary": "Molecule-tree exact match, molecule Dice, and reaction-step Dice ignore reaction-template identity.",
            "excluded_claim": "Official reaction-template Top-1/5/10 is not reported because DGTA outputs do not contain the PaRoutes template identifiers/SMARTS.",
            "route_rank": "First stock-connected route only; each method contributes at most one route per target.",
            "repeated_molecule_semantics": "Ordered AND-state actions are replayed on the current frontier; a molecule reintroduced later may use a different action. reaction_count counts unfolded tree reaction nodes, while search_action_count counts stored search actions.",
            "identity_edge_semantics": "A canonical edge product -> [product] is a graph self-loop, not a finite chemical transformation. It is excluded from molecule-tree reconstruction and reaction_count, and reported as ignored_identity_action_count; search_action_count still includes it.",
        },
        "sources": {
            "targets": {"path": str(args.targets), "sha256": targets_sha256},
            "stock": {"path": str(args.stock), "sha256": stock_sha256},
            "references": {"path": str(args.references), "sha256": file_hash(args.references), "md5": reference_md5},
            "cascade_comparison": {"path": str(cascade_path), "sha256": cascade_sha256},
            "ordered_route_detail_fingerprints": detail_fingerprints,
        },
        "methods": method_summaries,
        "pairwise_quality_on_common_successes": {
            "weighted_vs_meea": pairwise_quality(rows, "simplified_weighted_astar_stage1", "meea_shared_heuristic"),
            "weighted_vs_mcts": pairwise_quality(rows, "simplified_weighted_astar_stage1", "mcts_first_solution"),
            "cascade_vs_weighted": pairwise_quality(rows, "simplified_three_stage_cascade", "simplified_weighted_astar_stage1"),
        },
        "outputs": {
            "per_target_jsonl": {"path": str(details_path), "sha256": file_hash(details_path)},
            "per_target_csv": {"path": str(csv_path), "sha256": file_hash(csv_path)},
            "route_files": route_files,
        },
    }
    output_path = args.output_dir / "summary.json"
    output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
