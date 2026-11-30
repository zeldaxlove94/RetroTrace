# Isolated copy of the existing occurrence-aware CPU route parsers.
from __future__ import annotations
from typing import Any
from rdkit import Chem

def canonical_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError(f"Invalid molecule SMILES: {smiles!r}")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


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
