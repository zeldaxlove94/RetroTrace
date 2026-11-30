#!/usr/bin/env python
"""Train DGTA-Retro-v2 with typed existing-bond edits and edit counts.

The first v2 stage covers edits on bonds already present in the product:
none, delete, set_single, set_double, and set_triple.  Records requiring a
non-adjacent add_single action are retained but explicitly marked unsupported
for the complete-edit metric.  A graph-level 0/1/2/3 edit-count head controls
sparse structured decoding.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from torch import nn
from torch.utils.data import DataLoader, Dataset

from train_dgta_retro_v1 import (
    GINEBlock,
    binary_stats,
    mol_to_graph,
    read_template_class_counts,
    template_training_loss,
)


BOND_ACTIONS = ("none", "delete", "set_single", "set_double", "set_triple")
TARGET_ORDER_TO_CLASS = {1.0: 2, 2.0: 3, 3.0: 4}


def order_value(value):
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def typed_edit(edit: dict) -> tuple[str, int | None]:
    """Return (kind, class); kind is existing, add, none, or unsupported."""
    product_order = order_value(edit.get("product_order"))
    reactant_order = order_value(edit.get("reactant_order"))
    if product_order is not None and reactant_order is None:
        return "existing", 1
    if product_order is None and reactant_order is not None:
        if math.isclose(reactant_order, 1.0, abs_tol=1e-6):
            return "add", None
        return "unsupported", None
    if (
        product_order is not None
        and reactant_order is not None
        and not math.isclose(product_order, reactant_order, abs_tol=1e-6)
    ):
        for target_order, class_index in TARGET_ORDER_TO_CLASS.items():
            if math.isclose(reactant_order, target_order, abs_tol=1e-6):
                return "existing", class_index
        return "unsupported", None
    return "none", None


def invalid_same_order_class(bond: Chem.Bond) -> int:
    order = float(bond.GetBondTypeAsDouble())
    for target_order, class_index in TARGET_ORDER_TO_CLASS.items():
        if math.isclose(order, target_order, abs_tol=1e-6):
            return class_index
    return -1


def reaction_graph(row: dict):
    mapped = row.get("mapped_product_smiles") or row.get("product_smiles", "")
    mol = Chem.MolFromSmiles(mapped)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    base = mol_to_graph(mapped)
    if base is None:
        return None

    center_maps = {int(value) for value in row.get("reaction_center_atom_maps", [])}
    edits = row.get("product_bond_edits", [])
    edit_lookup: dict[tuple[int, int], int] = {}
    add_required = False
    unsupported_actions = 0
    for edit in edits if isinstance(edits, list) else []:
        if not isinstance(edit, dict):
            unsupported_actions += 1
            continue
        maps = edit.get("atom_maps", [])
        if not isinstance(maps, list) or len(maps) != 2:
            unsupported_actions += 1
            continue
        try:
            atom_a, atom_b = sorted((int(maps[0]), int(maps[1])))
        except (TypeError, ValueError):
            unsupported_actions += 1
            continue
        center_maps.update((atom_a, atom_b))
        kind, class_index = typed_edit(edit)
        if kind == "existing" and class_index is not None:
            edit_lookup[(atom_a, atom_b)] = class_index
        elif kind == "add":
            add_required = True
        elif kind == "unsupported":
            unsupported_actions += 1

    atom_y = torch.tensor(
        [float(atom.GetAtomMapNum() in center_maps) for atom in mol.GetAtoms()],
        dtype=torch.float32,
    )
    bond_pairs, bond_y, invalid_classes = [], [], []
    supported_keys = set()
    for bond in mol.GetBonds():
        atom_i, atom_j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        map_i = mol.GetAtomWithIdx(atom_i).GetAtomMapNum()
        map_j = mol.GetAtomWithIdx(atom_j).GetAtomMapNum()
        key = tuple(sorted((map_i, map_j)))
        class_index = edit_lookup.get(key, 0)
        if class_index:
            supported_keys.add(key)
        bond_pairs.append((atom_i, atom_j))
        bond_y.append(class_index)
        invalid_classes.append(invalid_same_order_class(bond))

    missing_existing = len(edit_lookup) - len(supported_keys)
    supported_edit_count = sum(class_index > 0 for class_index in bond_y)
    if supported_edit_count > 3:
        unsupported_actions += supported_edit_count - 3
    base.update(
        {
            "atom_y": atom_y,
            "bond_index": (
                torch.tensor(bond_pairs, dtype=torch.long).t().contiguous()
                if bond_pairs
                else torch.empty((2, 0), dtype=torch.long)
            ),
            "bond_y": torch.tensor(bond_y, dtype=torch.long),
            "bond_invalid_class": torch.tensor(invalid_classes, dtype=torch.long),
            "count_y": min(supported_edit_count, 3),
            "add_required": add_required,
            "unsupported_actions": unsupported_actions + missing_existing,
        }
    )
    return base


class TypedEditDataset(Dataset):
    def __init__(self, path: Path, max_records=None):
        self.graphs, self.labels = [], []
        self.invalid = self.add_required = self.unsupported_actions = 0
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if max_records is not None and len(self.labels) >= max_records:
                    break
                if not line.strip():
                    continue
                row = json.loads(line)
                label = int(row.get("template_index", -1))
                graph = reaction_graph(row)
                if graph is None or label < 0:
                    self.invalid += 1
                    continue
                self.add_required += int(graph["add_required"])
                self.unsupported_actions += graph["unsupported_actions"]
                self.graphs.append(graph)
                self.labels.append(label)
        if not self.labels:
            raise RuntimeError(f"No valid records in {path}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.graphs[index], self.labels[index]


def collate(batch):
    xs, edge_indices, edge_attrs, atom_batches = [], [], [], []
    atom_y, bond_indices, bond_y, bond_batches, invalid_classes = [], [], [], [], []
    labels, count_y, add_required = [], [], []
    offset = 0
    for graph_id, (graph, label) in enumerate(batch):
        atoms = graph["x"].shape[0]
        bonds = graph["bond_y"].numel()
        xs.append(graph["x"])
        atom_y.append(graph["atom_y"])
        labels.append(label)
        count_y.append(graph["count_y"])
        add_required.append(graph["add_required"])
        atom_batches.append(torch.full((atoms,), graph_id, dtype=torch.long))
        if graph["edge_index"].shape[1]:
            edge_indices.append(graph["edge_index"] + offset)
            edge_attrs.append(graph["edge_attr"])
        if bonds:
            bond_indices.append(graph["bond_index"] + offset)
            bond_y.append(graph["bond_y"])
            invalid_classes.append(graph["bond_invalid_class"])
            bond_batches.append(torch.full((bonds,), graph_id, dtype=torch.long))
        offset += atoms
    edge_dim = batch[0][0]["edge_attr"].shape[1]
    return {
        "x": torch.cat(xs),
        "edge_index": (
            torch.cat(edge_indices, 1)
            if edge_indices else torch.empty((2, 0), dtype=torch.long)
        ),
        "edge_attr": (
            torch.cat(edge_attrs)
            if edge_attrs else torch.empty((0, edge_dim), dtype=torch.float32)
        ),
        "batch": torch.cat(atom_batches),
        "atom_y": torch.cat(atom_y),
        "bond_index": (
            torch.cat(bond_indices, 1)
            if bond_indices else torch.empty((2, 0), dtype=torch.long)
        ),
        "bond_y": torch.cat(bond_y) if bond_y else torch.empty((0,), dtype=torch.long),
        "bond_batch": (
            torch.cat(bond_batches) if bond_batches else torch.empty((0,), dtype=torch.long)
        ),
        "bond_invalid_class": (
            torch.cat(invalid_classes) if invalid_classes else torch.empty((0,), dtype=torch.long)
        ),
        "count_y": torch.tensor(count_y, dtype=torch.long),
        "add_required": torch.tensor(add_required, dtype=torch.bool),
        "y": torch.tensor(labels, dtype=torch.long),
    }


class DGTARetroV2Typed(nn.Module):
    def __init__(self, in_dim, edge_dim, hidden, layers, classes, dropout):
        super().__init__()
        self.atom_encoder = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList(
            [GINEBlock(hidden, edge_dim, dropout) for _ in range(layers)]
        )
        self.atom_center_head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )
        self.bond_edit_head = nn.Sequential(
            nn.Linear(hidden * 3, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 5)
        )
        self.template_head = nn.Sequential(
            nn.Linear(hidden * 3, hidden * 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden * 2, classes),
        )
        self.edit_count_head = nn.Sequential(
            nn.Linear(hidden * 3, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 4)
        )

    def forward(self, data):
        hidden = torch.relu(self.atom_encoder(data["x"]))
        for block in self.blocks:
            hidden = block(hidden, data["edge_index"], data["edge_attr"])
        batch = data["batch"]
        graphs = data["y"].shape[0]
        atom_logits = self.atom_center_head(hidden).squeeze(-1)
        weights = torch.sigmoid(atom_logits) + 1e-6
        center_sum = torch.zeros((graphs, hidden.shape[1]), device=hidden.device)
        center_sum.index_add_(0, batch, hidden * weights[:, None])
        center_den = torch.zeros(graphs, device=hidden.device)
        center_den.index_add_(0, batch, weights)
        center_token = center_sum / center_den.clamp_min(1e-6)[:, None]
        mean = torch.zeros_like(center_token)
        mean.index_add_(0, batch, hidden)
        counts = torch.bincount(batch, minlength=graphs).clamp_min(1).to(hidden.dtype)
        mean = mean / counts[:, None]
        maximum = torch.full_like(mean, -1e9)
        for graph_id in range(graphs):
            maximum[graph_id] = hidden[batch == graph_id].max(0).values
        graph_token = torch.cat((mean, maximum, center_token), dim=1)
        atom_a, atom_b = data["bond_index"]
        bond_repr = torch.cat(
            (hidden[atom_a], hidden[atom_b], torch.abs(hidden[atom_a] - hidden[atom_b])),
            dim=1,
        )
        bond_logits = self.bond_edit_head(bond_repr)
        invalid = data["bond_invalid_class"]
        valid_rows = invalid >= 0
        if bool(valid_rows.any()):
            bond_logits = bond_logits.clone()
            bond_logits[valid_rows, invalid[valid_rows]] = -1e9
        return {
            "template": self.template_head(graph_token),
            "atom": atom_logits,
            "bond": bond_logits,
            "count": self.edit_count_head(graph_token),
        }


def class_weights(dataset: TypedEditDataset):
    atom_positive = sum(float(graph["atom_y"].sum()) for graph in dataset.graphs)
    atom_total = sum(graph["atom_y"].numel() for graph in dataset.graphs)
    atom_pos_weight = min(
        max((atom_total - atom_positive) / max(atom_positive, 1.0), 1.0), 20.0
    )
    bond_counts = torch.zeros(5, dtype=torch.float64)
    count_counts = torch.zeros(4, dtype=torch.float64)
    for graph in dataset.graphs:
        bond_counts += torch.bincount(graph["bond_y"], minlength=5)
        count_counts[graph["count_y"]] += 1
    bond_weights = torch.sqrt(bond_counts[0] / bond_counts.clamp_min(1.0)).clamp_max(20.0)
    count_weights = torch.sqrt(count_counts[0] / count_counts.clamp_min(1.0)).clamp_max(20.0)
    return atom_pos_weight, bond_weights.float(), count_weights.float(), bond_counts.long(), count_counts.long()


def structured_bond_predictions(bond_logits, count_logits, bond_batch, requested_counts=None):
    prediction = torch.zeros(bond_logits.shape[0], dtype=torch.long, device=bond_logits.device)
    count_prediction = count_logits.argmax(1)
    decode_counts = count_prediction if requested_counts is None else requested_counts
    action_class = bond_logits[:, 1:].argmax(1) + 1
    action_score = bond_logits[:, 1:].max(1).values - bond_logits[:, 0]
    for graph_id, requested in enumerate(decode_counts.tolist()):
        indices = torch.where(bond_batch == graph_id)[0]
        take = min(requested, indices.numel())
        if take:
            selected = indices[action_score[indices].topk(take).indices]
            prediction[selected] = action_class[selected]
    return prediction, count_prediction


def confusion_metrics(confusion: torch.Tensor):
    per_class_f1 = []
    for label in range(confusion.shape[0]):
        true_positive = int(confusion[label, label])
        false_positive = int(confusion[:, label].sum()) - true_positive
        false_negative = int(confusion[label, :].sum()) - true_positive
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        per_class_f1.append(2 * precision * recall / max(precision + recall, 1e-12))
    edit_true_positive = int(confusion[1:, 1:].sum())
    edit_false_positive = int(confusion[0, 1:].sum())
    edit_false_negative = int(confusion[1:, 0].sum())
    precision = edit_true_positive / max(edit_true_positive + edit_false_positive, 1)
    recall = edit_true_positive / max(edit_true_positive + edit_false_negative, 1)
    typed_correct = int(confusion[1:, 1:].diag().sum())
    return {
        "bond_accuracy": float(confusion.diag().sum()) / max(int(confusion.sum()), 1),
        "bond_macro_f1": sum(per_class_f1) / len(per_class_f1),
        "edit_detection_precision": precision,
        "edit_detection_recall": recall,
        "edit_detection_f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "typed_accuracy_when_edit_bond_detected": typed_correct / max(edit_true_positive, 1),
        "bond_confusion": confusion.tolist(),
    }


@torch.no_grad()
def evaluate(model, loader, device, losses):
    model.eval()
    totals = {"records": 0, "template_loss": 0.0, "atom_loss": 0.0, "bond_loss": 0.0, "count_loss": 0.0}
    top = {1: 0, 5: 0, 10: 0}
    atom_tp = atom_fp = atom_fn = 0
    confusion = torch.zeros((5, 5), dtype=torch.long)
    count_confusion = torch.zeros((4, 4), dtype=torch.long)
    exact_all = exact_representable = 0
    oracle_count_exact_all = oracle_count_exact_representable = 0
    representable_records = 0
    with_action_records = without_action_records = 0
    exact_with_actions = exact_without_actions = 0
    ce = nn.CrossEntropyLoss()
    for data in loader:
        data = {key: value.to(device) for key, value in data.items()}
        output = model(data)
        records = data["y"].numel()
        totals["records"] += records
        totals["template_loss"] += float(ce(output["template"], data["y"])) * records
        totals["atom_loss"] += float(losses["atom"](output["atom"], data["atom_y"])) * data["atom_y"].numel()
        totals["bond_loss"] += float(losses["bond"](output["bond"], data["bond_y"])) * data["bond_y"].numel()
        totals["count_loss"] += float(losses["count"](output["count"], data["count_y"])) * records
        template_prediction = output["template"].topk(10, 1).indices
        for k in top:
            top[k] += int((template_prediction[:, :k] == data["y"][:, None]).any(1).sum())
        tp, fp, fn = binary_stats(output["atom"], data["atom_y"], 0.5)
        atom_tp += tp; atom_fp += fp; atom_fn += fn
        bond_prediction, count_prediction = structured_bond_predictions(
            output["bond"], output["count"], data["bond_batch"]
        )
        oracle_count_prediction, _ = structured_bond_predictions(
            output["bond"], output["count"], data["bond_batch"], data["count_y"]
        )
        encoded = data["bond_y"] * 5 + bond_prediction
        confusion += torch.bincount(encoded.cpu(), minlength=25).reshape(5, 5)
        count_encoded = data["count_y"] * 4 + count_prediction
        count_confusion += torch.bincount(count_encoded.cpu(), minlength=16).reshape(4, 4)
        for graph_id in range(records):
            mask = data["bond_batch"] == graph_id
            existing_exact = bool(torch.equal(bond_prediction[mask], data["bond_y"][mask]))
            oracle_count_existing_exact = bool(
                torch.equal(oracle_count_prediction[mask], data["bond_y"][mask])
            )
            representable = not bool(data["add_required"][graph_id])
            exact_all += int(existing_exact and representable)
            oracle_count_exact_all += int(oracle_count_existing_exact and representable)
            has_actions = bool(data["count_y"][graph_id]) or bool(data["add_required"][graph_id])
            if has_actions:
                with_action_records += 1
                exact_with_actions += int(existing_exact and representable)
            else:
                without_action_records += 1
                exact_without_actions += int(existing_exact)
            if representable:
                representable_records += 1
                exact_representable += int(existing_exact)
                oracle_count_exact_representable += int(oracle_count_existing_exact)
    records = max(totals["records"], 1)
    atom_precision = atom_tp / max(atom_tp + atom_fp, 1)
    atom_recall = atom_tp / max(atom_tp + atom_fn, 1)
    result = {
        "template_loss": totals["template_loss"] / records,
        **{f"top{k}": top[k] / records for k in top},
        "atom_center_precision": atom_precision,
        "atom_center_recall": atom_recall,
        "atom_center_f1": 2 * atom_precision * atom_recall / max(atom_precision + atom_recall, 1e-12),
        "count_loss": totals["count_loss"] / records,
        "edit_count_accuracy": float(count_confusion.diag().sum()) / max(int(count_confusion.sum()), 1),
        "edit_count_confusion": count_confusion.tolist(),
        "complete_typed_edit_exact_all": exact_all / records,
        "complete_typed_edit_exact_representable": exact_representable / max(representable_records, 1),
        "complete_typed_edit_exact_oracle_count_all": oracle_count_exact_all / records,
        "complete_typed_edit_exact_oracle_count_representable": (
            oracle_count_exact_representable / max(representable_records, 1)
        ),
        "complete_typed_edit_exact_with_actions": (
            exact_with_actions / max(with_action_records, 1)
        ),
        "complete_typed_edit_exact_without_actions": (
            exact_without_actions / max(without_action_records, 1)
        ),
        "records_with_actions": with_action_records,
        "records_without_actions": without_action_records,
        "representable_records": representable_records,
        "add_required_records": records - representable_records,
        **confusion_metrics(confusion),
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--train-file", type=Path)
    parser.add_argument("--validation-file", type=Path)
    parser.add_argument("--template-vocab", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--lambda-template", type=float, default=0.2)
    parser.add_argument("--lambda-atom", type=float, default=0.2)
    parser.add_argument("--lambda-bond", type=float, default=1.0)
    parser.add_argument("--lambda-count", type=float, default=0.5)
    parser.add_argument("--template-loss", choices=("cross-entropy", "logit-adjusted"), default="cross-entropy")
    parser.add_argument("--logit-adjustment-tau", type=float, default=1.0)
    parser.add_argument("--max-train", type=int)
    parser.add_argument("--max-validation", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--report-to", choices=("none", "wandb"), default="none")
    parser.add_argument("--wandb-project", default="dgta-retro-v2")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--run-name")
    parser.add_argument("--patience", type=int, default=8)
    args = parser.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    wandb_run = None
    if args.report_to == "wandb":
        try:
            import wandb
        except ImportError as exc:
            raise RuntimeError("--report-to wandb requires the wandb package") from exc
        wandb_config = {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        }
        wandb_run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.run_name,
            mode=args.wandb_mode,
            config=wandb_config,
        )
    train_file = args.train_file or args.input_dir / "train.model.jsonl"
    validation_file = args.validation_file or args.input_dir / "validation.model.jsonl"
    template_vocab = args.template_vocab or args.input_dir / "template_vocab.jsonl"
    classes = sum(1 for _ in template_vocab.open(encoding="utf-8"))
    datasets = {
        "train": TypedEditDataset(train_file, args.max_train),
        "validation": TypedEditDataset(validation_file, args.max_validation),
    }
    for split, dataset in datasets.items():
        print(json.dumps({
            "split": split, "records": len(dataset), "invalid": dataset.invalid,
            "add_required_records": dataset.add_required,
            "unsupported_actions": dataset.unsupported_actions,
        }), flush=True)
    loaders = {
        split: DataLoader(
            dataset, batch_size=args.batch_size, shuffle=split == "train",
            collate_fn=collate, num_workers=0, pin_memory=device.type == "cuda",
        )
        for split, dataset in datasets.items()
    }
    atom_weight, bond_weights, count_weights, bond_counts, count_counts = class_weights(datasets["train"])
    template_counts = read_template_class_counts(train_file, classes)
    print(json.dumps({
        "bond_actions": BOND_ACTIONS,
        "atom_pos_weight": atom_weight,
        "bond_class_counts": bond_counts.tolist(),
        "bond_class_weights": bond_weights.tolist(),
        "edit_count_counts": count_counts.tolist(),
        "edit_count_weights": count_weights.tolist(),
    }), flush=True)
    sample = datasets["train"][0][0]
    model = DGTARetroV2Typed(
        sample["x"].shape[1], sample["edge_attr"].shape[1], args.hidden_dim,
        args.layers, classes, args.dropout,
    ).to(device)
    losses = {
        "atom": nn.BCEWithLogitsLoss(pos_weight=torch.tensor(atom_weight, device=device)),
        "bond": nn.CrossEntropyLoss(weight=bond_weights.to(device)),
        "count": nn.CrossEntropyLoss(weight=count_weights.to(device)),
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    history, best, best_epoch, epochs_without_improvement = [], -1.0, 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = {"records": 0, "total": 0.0, "template": 0.0, "atom": 0.0, "bond": 0.0, "count": 0.0}
        for data in loaders["train"]:
            data = {key: value.to(device, non_blocking=True) for key, value in data.items()}
            optimizer.zero_grad(set_to_none=True)
            output = model(data)
            template_loss = template_training_loss(
                output["template"], data["y"], template_counts,
                args.template_loss, args.logit_adjustment_tau,
            )
            atom_loss = losses["atom"](output["atom"], data["atom_y"])
            bond_loss = losses["bond"](output["bond"], data["bond_y"])
            count_loss = losses["count"](output["count"], data["count_y"])
            total_loss = (
                args.lambda_template * template_loss + args.lambda_atom * atom_loss
                + args.lambda_bond * bond_loss + args.lambda_count * count_loss
            )
            total_loss.backward()
            optimizer.step()
            records = data["y"].numel()
            running["records"] += records
            for name, value in (
                ("total", total_loss), ("template", template_loss),
                ("atom", atom_loss), ("bond", bond_loss), ("count", count_loss),
            ):
                running[name] += float(value) * records
        validation = evaluate(model, loaders["validation"], device, losses)
        record = {
            "epoch": epoch,
            **{f"train_{name}_loss": running[name] / running["records"] for name in ("total", "template", "atom", "bond", "count")},
            **{f"val_{key}": value for key, value in validation.items()},
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        if wandb_run is not None:
            wandb_run.log(record, step=epoch)
        score = validation["complete_typed_edit_exact_all"]
        if score > best:
            best, best_epoch = score, epoch
            epochs_without_improvement = 0
            torch.save({
                "model": model.state_dict(), "config": vars(args),
                "in_dim": sample["x"].shape[1], "edge_dim": sample["edge_attr"].shape[1],
                "classes": classes, "bond_actions": BOND_ACTIONS,
                "selection_metric": "complete_typed_edit_exact_all",
            }, args.output_dir / "best.pt")
        else:
            epochs_without_improvement += 1
        if args.patience > 0 and epochs_without_improvement >= args.patience:
            print(json.dumps({
                "early_stopping": True,
                "epoch": epoch,
                "best_epoch": best_epoch,
                "patience": args.patience,
            }), flush=True)
            break
    checkpoint = torch.load(args.output_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    best_validation = evaluate(model, loaders["validation"], device, losses)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    result = {
        "model": "DGTA-Retro-v2-typed-existing-bond",
        "device": str(device), "n_template_classes": classes,
        "bond_actions": BOND_ACTIONS, "best_epoch": best_epoch,
        "selection_metric": "complete_typed_edit_exact_all",
        "best_validation": best_validation, "history": history, "config": config,
        "label_stats": {
            "atom_pos_weight": atom_weight,
            "bond_class_counts": bond_counts.tolist(),
            "bond_class_weights": bond_weights.tolist(),
            "edit_count_counts": count_counts.tolist(),
            "edit_count_weights": count_weights.tolist(),
        },
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"best_epoch": best_epoch, "validation": best_validation}, indent=2), flush=True)
    if wandb_run is not None:
        wandb_run.summary["best_epoch"] = best_epoch
        for key, value in best_validation.items():
            if isinstance(value, (int, float)):
                wandb_run.summary[f"best_validation/{key}"] = value
        wandb_run.finish()


if __name__ == "__main__":
    main()
