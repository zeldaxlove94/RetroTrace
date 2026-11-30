#!/usr/bin/env python
"""Convert DGTA typed-edit predictions into completion-model chat inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import torch
from rdkit import Chem
from torch.utils.data import DataLoader, Dataset

from prepare_dgta_retro_v2_sft import (
    SYSTEM_PROMPT,
    edit_prompt,
    normalized_edits,
    product_prompt,
    target_precursors,
)
from train_dgta_retro_v2_typed import (
    BOND_ACTIONS,
    DGTARetroV2Typed,
    collate,
    reaction_graph,
    structured_bond_predictions,
)


class PredictionDataset(Dataset):
    def __init__(self, path: Path, max_records=None):
        self.rows, self.graphs, self.invalid = [], [], 0
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if max_records is not None and len(self.rows) >= max_records:
                    break
                if not line.strip():
                    continue
                row = json.loads(line)
                graph = reaction_graph(row)
                if graph is None:
                    self.invalid += 1
                    continue
                self.rows.append(row)
                self.graphs.append(graph)
        if not self.rows:
            raise RuntimeError(f"No valid records in {path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        label = max(int(self.rows[index].get("template_index", -1)), 0)
        return self.graphs[index], label


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atom_stats(probabilities: torch.Tensor, targets: torch.Tensor, threshold: float):
    prediction = probabilities >= threshold
    truth = targets.bool()
    true_positive = int((prediction & truth).sum())
    false_positive = int((prediction & ~truth).sum())
    false_negative = int((~prediction & truth).sum())
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
    }


def calibrate_threshold(probabilities: torch.Tensor, targets: torch.Tensor):
    candidates = [atom_stats(probabilities, targets, step / 20) for step in range(1, 20)]
    return max(candidates, key=lambda item: (item["f1"], item["threshold"]))


def entropy(probabilities: torch.Tensor, normalizer: float = 1.0) -> float:
    value = -(probabilities * probabilities.clamp_min(1e-12).log()).sum()
    return float(value) / normalizer


def confidence_features(
    output: dict,
    atom_mask: torch.Tensor,
    bond_mask: torch.Tensor,
    predicted_count: int,
    atom_threshold: float,
) -> dict[str, float | int]:
    atom_probabilities = output["atom"][atom_mask].sigmoid().detach().float().cpu()
    count_probabilities = output["count"].softmax(-1).detach().float().cpu()
    template_probabilities = output["template"].softmax(-1).detach().float().cpu()
    # The caller slices the graph-level tensors to one row before passing them.
    count_row = count_probabilities.squeeze(0)
    template_row = template_probabilities.squeeze(0)
    count_top = count_row.topk(2).values
    template_top = template_row.topk(min(2, template_row.numel())).values
    atom_binary_entropy = -(
        atom_probabilities * atom_probabilities.clamp_min(1e-12).log()
        + (1 - atom_probabilities)
        * (1 - atom_probabilities).clamp_min(1e-12).log()
    ) / math.log(2)

    bond_logits = output["bond"][bond_mask].detach().float().cpu()
    features: dict[str, float | int] = {
        "num_atoms": int(atom_probabilities.numel()),
        "num_bonds": int(bond_logits.shape[0]),
        "predicted_count": int(predicted_count),
        **{f"count_probability_{i}": float(count_row[i]) for i in range(4)},
        "count_confidence": float(count_top[0]),
        "count_margin": float(count_top[0] - count_top[1]),
        "count_entropy": entropy(count_row, math.log(count_row.numel())),
        "template_confidence": float(template_top[0]),
        "template_margin": float(
            template_top[0] - template_top[1] if template_top.numel() > 1 else template_top[0]
        ),
        "template_entropy": entropy(template_row, math.log(template_row.numel())),
        "atom_probability_max": float(atom_probabilities.max()),
        "atom_probability_mean": float(atom_probabilities.mean()),
        "atom_probability_std": float(atom_probabilities.std(unbiased=False)),
        "atom_entropy_mean": float(atom_binary_entropy.mean()),
        "atom_above_threshold_count": int((atom_probabilities >= atom_threshold).sum()),
        "atom_above_threshold_fraction": float(
            (atom_probabilities >= atom_threshold).float().mean()
        ),
    }
    if not bond_logits.numel():
        features.update({
            "bond_action_score_top1": 0.0,
            "bond_action_score_top2": 0.0,
            "bond_action_score_top3": 0.0,
            "bond_action_score_mean": 0.0,
            "bond_action_score_std": 0.0,
            "bond_selected_score_mean": 0.0,
            "bond_selected_score_min": 0.0,
            "bond_selected_edit_probability_mean": 0.0,
            "bond_selected_edit_probability_min": 0.0,
            "bond_cutoff_margin": 0.0,
        })
        return features

    bond_probabilities = bond_logits.softmax(-1)
    action_scores = bond_logits[:, 1:].max(-1).values - bond_logits[:, 0]
    edit_probabilities = 1.0 - bond_probabilities[:, 0]
    sorted_scores, sorted_indices = action_scores.sort(descending=True)
    top_values = sorted_scores[:3].tolist()
    top_values += [0.0] * (3 - len(top_values))
    take = min(int(predicted_count), int(sorted_scores.numel()))
    if take:
        selected_indices = sorted_indices[:take]
        selected_scores = action_scores[selected_indices]
        selected_edit_probabilities = edit_probabilities[selected_indices]
        next_score = sorted_scores[take] if take < sorted_scores.numel() else sorted_scores[take - 1]
        cutoff_margin = sorted_scores[take - 1] - next_score
        selected_score_mean = float(selected_scores.mean())
        selected_score_min = float(selected_scores.min())
        selected_probability_mean = float(selected_edit_probabilities.mean())
        selected_probability_min = float(selected_edit_probabilities.min())
    else:
        cutoff_margin = -sorted_scores[0]
        selected_score_mean = selected_score_min = 0.0
        selected_probability_mean = selected_probability_min = 0.0
    features.update({
        "bond_action_score_top1": float(top_values[0]),
        "bond_action_score_top2": float(top_values[1]),
        "bond_action_score_top3": float(top_values[2]),
        "bond_action_score_mean": float(action_scores.mean()),
        "bond_action_score_std": float(action_scores.std(unbiased=False)),
        "bond_selected_score_mean": selected_score_mean,
        "bond_selected_score_min": selected_score_min,
        "bond_selected_edit_probability_mean": selected_probability_mean,
        "bond_selected_edit_probability_min": selected_probability_min,
        "bond_cutoff_margin": float(cutoff_margin),
    })
    return features


def action_from_bond(row: dict, bond: Chem.Bond, class_index: int):
    if class_index == 0:
        return None
    atom_a = bond.GetBeginAtom().GetAtomMapNum()
    atom_b = bond.GetEndAtom().GetAtomMapNum()
    if not atom_a or not atom_b:
        raise ValueError(f"Predicted edit endpoint lacks atom map for {row.get('reaction_id')}")
    atom_a, atom_b = sorted((int(atom_a), int(atom_b)))
    if class_index == 1:
        action = f"DELETE_BOND atoms={atom_a},{atom_b}"
    else:
        target_order = BOND_ACTIONS[class_index].removeprefix("set_")
        action = f"SET_BOND_ORDER atoms={atom_a},{atom_b} reactant_order={target_order}"
    return action, (atom_a, atom_b)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--product-output",
        type=Path,
        help="Optional row-aligned product-only completion input.",
    )
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument(
        "--gate-features-output",
        type=Path,
        help="Optional JSONL confidence features for a learned edit-reliability gate.",
    )
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--atom-threshold", type=float)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.atom_threshold is not None and not 0 < args.atom_threshold < 1:
        parser.error("--atom-threshold must be between 0 and 1")
    if args.gate_features_output is not None and args.atom_threshold is None:
        parser.error("--gate-features-output requires a fixed --atom-threshold")

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    dataset = PredictionDataset(args.input_file, args.max_records)
    if dataset.invalid:
        raise RuntimeError(
            f"Found {dataset.invalid} invalid records; row-aligned export requires zero invalid records"
        )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate,
        num_workers=0, pin_memory=device.type == "cuda",
    )
    model = DGTARetroV2Typed(
        checkpoint["in_dim"], checkpoint["edge_dim"], int(config["hidden_dim"]),
        int(config["layers"]), int(checkpoint["classes"]), float(config["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    details = []
    all_probabilities, all_targets = [], []
    row_offset = 0
    for batch in loader:
        batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        output = model(batch)
        bond_prediction, count_prediction = structured_bond_predictions(
            output["bond"], output["count"], batch["bond_batch"]
        )
        graph_count = batch["y"].numel()
        for graph_id in range(graph_count):
            row = dataset.rows[row_offset + graph_id]
            mapped = row.get("mapped_product_smiles") or row.get("product_smiles", "")
            mol = Chem.MolFromSmiles(mapped)
            atom_mask = batch["batch"] == graph_id
            bond_mask = batch["bond_batch"] == graph_id
            probabilities = output["atom"][atom_mask].sigmoid().detach().cpu()
            targets = batch["atom_y"][atom_mask].detach().cpu()
            classes = bond_prediction[bond_mask].detach().cpu().tolist()
            if mol is None or mol.GetNumAtoms() != probabilities.numel() or mol.GetNumBonds() != len(classes):
                raise RuntimeError(f"Graph alignment failed for reaction {row.get('reaction_id')}")
            actions, edit_endpoints = [], set()
            for bond, class_index in zip(mol.GetBonds(), classes):
                result = action_from_bond(row, bond, class_index)
                if result is not None:
                    action, endpoints = result
                    actions.append(action)
                    edit_endpoints.update(endpoints)
            details.append({
                "row": row,
                "mol": mol,
                "atom_probabilities": probabilities,
                "predicted_actions": sorted(set(actions)),
                "edit_endpoints": edit_endpoints,
                "predicted_edit_count": int(count_prediction[graph_id]),
                "confidence_features": confidence_features(
                    {
                        "atom": output["atom"],
                        "bond": output["bond"],
                        "count": output["count"][graph_id : graph_id + 1],
                        "template": output["template"][graph_id : graph_id + 1],
                    },
                    atom_mask,
                    bond_mask,
                    int(count_prediction[graph_id]),
                    args.atom_threshold if args.atom_threshold is not None else 0.5,
                ),
            })
            all_probabilities.append(probabilities)
            all_targets.append(targets)
        row_offset += graph_count
    if row_offset != len(dataset):
        raise RuntimeError("Prediction count does not match input records")

    probabilities = torch.cat(all_probabilities)
    targets = torch.cat(all_targets)
    if args.atom_threshold is None:
        threshold_metrics = calibrate_threshold(probabilities, targets)
        threshold_source = "selected_on_this_input_by_atom_f1"
    else:
        threshold_metrics = atom_stats(probabilities, targets, args.atom_threshold)
        threshold_source = "fixed_cli"
    threshold = threshold_metrics["threshold"]

    counts = Counter()
    predicted_count_histogram = Counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.product_output is not None:
        args.product_output.parent.mkdir(parents=True, exist_ok=True)
    if args.gate_features_output is not None:
        args.gate_features_output.parent.mkdir(parents=True, exist_ok=True)
    product_stream = (
        args.product_output.open("w", encoding="utf-8")
        if args.product_output is not None else None
    )
    feature_stream = (
        args.gate_features_output.open("w", encoding="utf-8")
        if args.gate_features_output is not None else None
    )
    with args.output.open("w", encoding="utf-8") as stream:
        for item in details:
            row, mol = item["row"], item["mol"]
            center_maps = set(item["edit_endpoints"])
            for atom, probability in zip(mol.GetAtoms(), item["atom_probabilities"].tolist()):
                if probability >= threshold and atom.GetAtomMapNum():
                    center_maps.add(int(atom.GetAtomMapNum()))
            predicted_actions = item["predicted_actions"]
            oracle_actions = normalized_edits(row)
            prompt_row = dict(row)
            prompt_row["reaction_center_atom_maps"] = sorted(center_maps)
            target = target_precursors(row)
            true_has_pair_edits = bool(oracle_actions)
            template_index = int(row.get("template_index", -1))
            shared_metadata = {
                "split": row.get("split"),
                "template_index": template_index,
                "template_seen_in_train_vocab": template_index >= 0,
                "full_train_template_frequency": int(
                    row.get("full_train_template_frequency", 0)
                ),
                "has_pair_edits": true_has_pair_edits,
                "true_num_pair_edits": len(oracle_actions),
                "predicted_num_pair_edits": len(predicted_actions),
                "predicted_edit_exact": set(predicted_actions) == set(oracle_actions),
                "true_add_required": any(
                    action.startswith("ADD_BOND") for action in oracle_actions
                ),
            }
            counts["records"] += 1
            counts["predicted_edit_exact"] += set(predicted_actions) == set(oracle_actions)
            counts["true_with_pair_edits"] += true_has_pair_edits
            counts["predicted_with_pair_edits"] += bool(predicted_actions)
            counts["true_add_required"] += any(action.startswith("ADD_BOND") for action in oracle_actions)
            predicted_count_histogram[str(len(predicted_actions))] += 1
            example = {
                "reaction_id": row.get("reaction_id"),
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": edit_prompt(prompt_row, predicted_actions)},
                    {"role": "assistant", "content": target},
                ],
                "metadata": {
                    **shared_metadata,
                    "mode": "dgta_predicted_edit_conditioned",
                    "predicted_center_atom_maps": sorted(center_maps),
                    "atom_threshold": threshold,
                },
            }
            stream.write(json.dumps(example) + "\n")
            if feature_stream is not None:
                feature_stream.write(json.dumps({
                    "reaction_id": row.get("reaction_id"),
                    "features": item["confidence_features"],
                    "label_predicted_edit_exact": shared_metadata["predicted_edit_exact"],
                    "metadata": shared_metadata,
                }) + "\n")
            if product_stream is not None:
                product_example = {
                    "reaction_id": row.get("reaction_id"),
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": product_prompt(row)},
                        {"role": "assistant", "content": target},
                    ],
                    "metadata": {
                        **shared_metadata,
                        "mode": "product_only",
                    },
                }
                product_stream.write(json.dumps(product_example) + "\n")
    if product_stream is not None:
        product_stream.close()
    if feature_stream is not None:
        feature_stream.close()

    audit = {
        "model": "DGTA-Retro-v2-typed-existing-bond",
        "input_file": str(args.input_file),
        "checkpoint": str(args.checkpoint),
        "output": str(args.output),
        "product_output": str(args.product_output) if args.product_output else None,
        "gate_features_output": (
            str(args.gate_features_output) if args.gate_features_output else None
        ),
        "device": str(device),
        "records": len(details),
        "counts": dict(counts),
        "rates": {
            "predicted_edit_exact": counts["predicted_edit_exact"] / len(details),
            "true_with_pair_edits": counts["true_with_pair_edits"] / len(details),
            "predicted_with_pair_edits": counts["predicted_with_pair_edits"] / len(details),
            "true_add_required": counts["true_add_required"] / len(details),
        },
        "predicted_edit_count_histogram": dict(
            sorted(predicted_count_histogram.items(), key=lambda item: int(item[0]))
        ),
        "atom_center_calibration": {
            "source": threshold_source,
            **threshold_metrics,
            "policy": "predicted edit endpoints are always included in center maps",
        },
        "output_sha256": sha256(args.output),
    }
    if args.product_output is not None:
        audit["product_output_sha256"] = sha256(args.product_output)
    if args.gate_features_output is not None:
        audit["gate_features_output_sha256"] = sha256(args.gate_features_output)
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.audit.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
