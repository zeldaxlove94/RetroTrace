#!/usr/bin/env python
"""DGTA-Retro v1: reaction-center-aware product graph template policy.

Inputs are Stage 7 JSONL records. The model jointly learns:
  1. retrosynthesis template classification;
  2. atom-level reaction-center prediction;
  3. product-bond edit prediction (none / disconnect / change order).

The predicted atom-center probabilities form a reaction-center graph token.
No ground-truth center labels are used in the forward path at inference time.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from rdkit import Chem
from torch import nn
from torch.utils.data import DataLoader, Dataset

from train_gine_template_baseline import GINEBlock, mol_to_graph


def order_value(value):
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def edit_class(edit: dict) -> int:
    """Return retrosynthetic product-bond edit class.

    1: delete a product bond (formed in the forward reaction)
    2: change its order
    0: unsupported/no product-side bond edit
    """
    product_order = order_value(edit.get("product_order"))
    reactant_order = order_value(edit.get("reactant_order"))
    if product_order is not None and reactant_order is None:
        return 1
    if product_order is not None and reactant_order is not None and not math.isclose(product_order, reactant_order):
        return 2
    return 0


def reaction_graph(row: dict):
    mapped = row.get("mapped_product_smiles") or row.get("product_smiles", "")
    mol = Chem.MolFromSmiles(mapped)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    base = mol_to_graph(mapped)
    if base is None:
        return None

    map_to_idx = {a.GetAtomMapNum(): a.GetIdx() for a in mol.GetAtoms() if a.GetAtomMapNum()}
    center_maps = {int(x) for x in row.get("reaction_center_atom_maps", [])}
    edits = row.get("product_bond_edits", [])
    for edit in edits:
        center_maps.update(int(x) for x in edit.get("atom_maps", []) if x is not None)
    atom_y = torch.tensor(
        [float(a.GetAtomMapNum() in center_maps) for a in mol.GetAtoms()], dtype=torch.float32
    )

    edit_lookup = {}
    for edit in edits:
        maps = edit.get("atom_maps", [])
        if len(maps) != 2:
            continue
        cls = edit_class(edit)
        if cls:
            edit_lookup[tuple(sorted((int(maps[0]), int(maps[1]))))] = cls

    bond_pairs, bond_y = [], []
    supported_edits = set()
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        mi, mj = mol.GetAtomWithIdx(i).GetAtomMapNum(), mol.GetAtomWithIdx(j).GetAtomMapNum()
        key = tuple(sorted((mi, mj)))
        cls = edit_lookup.get(key, 0)
        if cls:
            supported_edits.add(key)
        bond_pairs.append((i, j)); bond_y.append(cls)

    base["atom_y"] = atom_y
    base["bond_index"] = (torch.tensor(bond_pairs, dtype=torch.long).t().contiguous()
                          if bond_pairs else torch.empty((2, 0), dtype=torch.long))
    base["bond_y"] = torch.tensor(bond_y, dtype=torch.long)
    base["unsupported_bond_edits"] = len(edit_lookup) - len(supported_edits)
    return base


class DGTARetroDataset(Dataset):
    def __init__(self, path: Path, max_records=None, allow_unseen_labels=False):
        self.graphs, self.labels, self.freqs = [], [], []
        self.invalid = 0
        self.unsupported_bond_edits = 0
        with path.open(encoding="utf-8") as f:
            for line in f:
                if max_records is not None and len(self.labels) >= max_records:
                    break
                if not line.strip():
                    continue
                row = json.loads(line)
                label = int(row.get("template_index", -1))
                graph = reaction_graph(row)
                if graph is None or (label < 0 and not allow_unseen_labels):
                    self.invalid += 1
                    continue
                self.unsupported_bond_edits += graph.pop("unsupported_bond_edits")
                self.graphs.append(graph); self.labels.append(label)
                self.freqs.append(int(row.get("full_train_template_frequency", 0)))
        if not self.labels:
            raise RuntimeError(f"No valid records in {path}")

    def __len__(self): return len(self.labels)
    def __getitem__(self, idx): return self.graphs[idx], self.labels[idx]


def collate(batch):
    xs, edge_indices, edge_attrs, batches = [], [], [], []
    atom_y, bond_indices, bond_y, labels = [], [], [], []
    offset = 0
    for graph_id, (g, label) in enumerate(batch):
        n = g["x"].shape[0]
        xs.append(g["x"]); atom_y.append(g["atom_y"]); labels.append(label)
        batches.append(torch.full((n,), graph_id, dtype=torch.long))
        if g["edge_index"].shape[1]:
            edge_indices.append(g["edge_index"] + offset); edge_attrs.append(g["edge_attr"])
        if g["bond_index"].shape[1]:
            bond_indices.append(g["bond_index"] + offset); bond_y.append(g["bond_y"])
        offset += n
    return {
        "x": torch.cat(xs),
        "edge_index": torch.cat(edge_indices, 1) if edge_indices else torch.empty((2, 0), dtype=torch.long),
        "edge_attr": torch.cat(edge_attrs) if edge_attrs else torch.empty((0, 6), dtype=torch.float32),
        "batch": torch.cat(batches),
        "atom_y": torch.cat(atom_y),
        "bond_index": torch.cat(bond_indices, 1) if bond_indices else torch.empty((2, 0), dtype=torch.long),
        "bond_y": torch.cat(bond_y) if bond_y else torch.empty((0,), dtype=torch.long),
        "y": torch.tensor(labels, dtype=torch.long),
    }


class DGTARetroV1(nn.Module):
    def __init__(self, in_dim, edge_dim, hidden, layers, classes, dropout):
        super().__init__()
        self.atom_encoder = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList([GINEBlock(hidden, edge_dim, dropout) for _ in range(layers)])
        self.atom_center_head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )
        self.bond_edit_head = nn.Sequential(
            nn.Linear(hidden * 3, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 3)
        )
        self.template_head = nn.Sequential(
            nn.Linear(hidden * 3, hidden * 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden * 2, classes),
        )

    def forward(self, data):
        h = torch.relu(self.atom_encoder(data["x"]))
        for block in self.blocks:
            h = block(h, data["edge_index"], data["edge_attr"])
        batch = data["batch"]; ngraphs = data["y"].shape[0]

        atom_logits = self.atom_center_head(h).squeeze(-1)
        center_weight = torch.sigmoid(atom_logits) + 1e-6
        center_sum = torch.zeros((ngraphs, h.shape[1]), device=h.device).index_add_(0, batch, h * center_weight[:, None])
        center_den = torch.zeros((ngraphs,), device=h.device).index_add_(0, batch, center_weight).clamp_min(1e-6)
        center_token = center_sum / center_den[:, None]

        mean = torch.zeros_like(center_token).index_add_(0, batch, h)
        counts = torch.bincount(batch, minlength=ngraphs).clamp_min(1).to(h.dtype)
        mean = mean / counts[:, None]
        maximum = torch.full_like(mean, -1e9)
        for i in range(ngraphs):
            maximum[i] = h[batch == i].max(0).values

        if data["bond_index"].shape[1]:
            a, b = data["bond_index"]
            bond_repr = torch.cat([h[a], h[b], torch.abs(h[a] - h[b])], dim=1)
            bond_logits = self.bond_edit_head(bond_repr)
        else:
            bond_logits = h.new_empty((0, 3))
        template_logits = self.template_head(torch.cat([mean, maximum, center_token], dim=1))
        return {"template": template_logits, "atom": atom_logits, "bond": bond_logits}


def auxiliary_weights(dataset):
    atom_pos = sum(float(g["atom_y"].sum()) for g in dataset.graphs)
    atom_total = sum(g["atom_y"].numel() for g in dataset.graphs)
    atom_pos_weight = min(max((atom_total - atom_pos) / max(atom_pos, 1.0), 1.0), 20.0)
    bond_counts = torch.zeros(3, dtype=torch.float64)
    for g in dataset.graphs:
        bond_counts += torch.bincount(g["bond_y"], minlength=3)
    weights = torch.sqrt(bond_counts.sum() / bond_counts.clamp_min(1.0))
    weights = weights / weights[0]
    return float(atom_pos_weight), weights.float(), bond_counts.long().tolist()


def read_template_class_counts(path, classes):
    """Count labels in the complete train file, independent of smoke limits."""
    counts = torch.zeros(classes, dtype=torch.long)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            label = int(json.loads(line).get("template_index", -1))
            if 0 <= label < classes:
                counts[label] += 1
    if int(counts.sum()) == 0:
        raise RuntimeError(f"No template labels found in {path}")
    return counts


def template_training_loss(logits, target, class_counts, loss_name, tau):
    """Template loss used only for optimization; evaluation uses raw logits.

    Logit adjustment adds tau * log(class prior) inside cross entropy. This
    raises the training penalty for rare-class mistakes while leaving the
    model's inference logits and ranking unchanged.
    """
    if loss_name == "cross-entropy":
        return nn.functional.cross_entropy(logits, target)
    priors = class_counts.to(device=logits.device, dtype=logits.dtype)
    priors = priors.clamp_min(1) / priors.sum().clamp_min(1)
    adjusted_logits = logits + tau * priors.log().unsqueeze(0)
    return nn.functional.cross_entropy(adjusted_logits, target)


def binary_stats(logits, target, threshold=0.5):
    pred = logits.sigmoid() >= threshold; truth = target >= 0.5
    tp = int((pred & truth).sum()); fp = int((pred & ~truth).sum()); fn = int((~pred & truth).sum())
    return tp, fp, fn


@torch.no_grad()
def evaluate(model, loader, device, atom_loss_fn, bond_loss_fn, atom_threshold=0.5):
    model.eval(); totals = {"n": 0, "template_loss": 0.0, "atom_loss": 0.0, "bond_loss": 0.0}
    correct = {1: 0, 5: 0, 10: 0}; tp = fp = fn = 0
    atom_probabilities, atom_targets = [], []
    bond_confusion = torch.zeros((3, 3), dtype=torch.long)
    ce = nn.CrossEntropyLoss()
    for data in loader:
        data = {k: v.to(device) for k, v in data.items()}; out = model(data); n = len(data["y"])
        totals["n"] += n; totals["template_loss"] += float(ce(out["template"], data["y"])) * n
        totals["atom_loss"] += float(atom_loss_fn(out["atom"], data["atom_y"])) * data["atom_y"].numel()
        pred = out["template"].topk(10, 1).indices
        for k in correct: correct[k] += int((pred[:, :k] == data["y"][:, None]).any(1).sum())
        a, b, c = binary_stats(out["atom"], data["atom_y"], atom_threshold); tp += a; fp += b; fn += c
        atom_probabilities.append(out["atom"].sigmoid().detach().cpu())
        atom_targets.append(data["atom_y"].detach().cpu())
        if data["bond_y"].numel():
            totals["bond_loss"] += float(bond_loss_fn(out["bond"], data["bond_y"])) * data["bond_y"].numel()
            target = data["bond_y"].detach().cpu()
            prediction = out["bond"].argmax(1).detach().cpu()
            encoded = target * 3 + prediction
            bond_confusion += torch.bincount(encoded, minlength=9).reshape(3, 3)
    n = max(totals["n"], 1); precision = tp / max(tp + fp, 1); recall = tp / max(tp + fn, 1)
    bond_total = int(bond_confusion.sum())
    bond_accuracy = float(bond_confusion.diag().sum()) / max(bond_total, 1)
    per_class_f1 = []
    for label in range(3):
        cls_tp = int(bond_confusion[label, label])
        cls_fp = int(bond_confusion[:, label].sum()) - cls_tp
        cls_fn = int(bond_confusion[label, :].sum()) - cls_tp
        cls_precision = cls_tp / max(cls_tp + cls_fp, 1)
        cls_recall = cls_tp / max(cls_tp + cls_fn, 1)
        per_class_f1.append(2 * cls_precision * cls_recall / max(cls_precision + cls_recall, 1e-12))
    # Binary edit detection: confusing delete vs order-change still detects the
    # correct edited bond and is evaluated separately by the typed metrics.
    edit_tp = int(bond_confusion[1:, 1:].sum())
    edit_fp = int(bond_confusion[0, 1:].sum())
    edit_fn = int(bond_confusion[1:, 0].sum())
    edit_precision = edit_tp / max(edit_tp + edit_fp, 1)
    edit_recall = edit_tp / max(edit_tp + edit_fn, 1)
    typed_correct = int(bond_confusion[1:, 1:].diag().sum())
    typed_accuracy_when_detected = typed_correct / max(edit_tp, 1)
    atom_probabilities = torch.cat(atom_probabilities)
    atom_targets = torch.cat(atom_targets).bool()
    best_threshold, best_f1 = 0.5, 0.0
    for threshold in torch.arange(0.05, 1.0, 0.05):
        prediction = atom_probabilities >= threshold
        threshold_tp = int((prediction & atom_targets).sum())
        threshold_fp = int((prediction & ~atom_targets).sum())
        threshold_fn = int((~prediction & atom_targets).sum())
        threshold_precision = threshold_tp / max(threshold_tp + threshold_fp, 1)
        threshold_recall = threshold_tp / max(threshold_tp + threshold_fn, 1)
        threshold_f1 = 2 * threshold_precision * threshold_recall / max(threshold_precision + threshold_recall, 1e-12)
        if threshold_f1 > best_f1:
            best_threshold, best_f1 = float(threshold), threshold_f1
    return {
        "template_loss": totals["template_loss"] / n,
        **{f"top{k}": correct[k] / n for k in correct},
        "atom_center_precision": precision, "atom_center_recall": recall,
        "atom_center_f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "atom_center_threshold": atom_threshold,
        "atom_center_oracle_best_f1": best_f1,
        "atom_center_oracle_best_f1_threshold": best_threshold,
        "bond_edit_accuracy": bond_accuracy,
        "bond_edit_macro_f1": sum(per_class_f1) / len(per_class_f1),
        "bond_edit_detection_precision": edit_precision,
        "bond_edit_detection_recall": edit_recall,
        "bond_edit_detection_f1": 2 * edit_precision * edit_recall / max(edit_precision + edit_recall, 1e-12),
        "bond_edit_type_accuracy_when_detected": typed_accuracy_when_detected,
        "bond_edit_confusion": bond_confusion.tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, required=True); ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--hidden-dim", type=int, default=256); ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.15); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--lambda-atom", type=float, default=0.2); ap.add_argument("--lambda-bond", type=float, default=0.2)
    ap.add_argument("--template-loss", choices=("cross-entropy", "logit-adjusted"), default="cross-entropy")
    ap.add_argument("--logit-adjustment-tau", type=float, default=1.0)
    ap.add_argument("--max-train", type=int, default=None); ap.add_argument("--max-validation", type=int, default=None); ap.add_argument("--max-test", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--cpu", action="store_true"); args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda"); args.output_dir.mkdir(parents=True, exist_ok=True)
    classes = sum(1 for _ in (args.input_dir / "template_vocab.jsonl").open(encoding="utf-8"))
    limits = {"train": args.max_train, "validation": args.max_validation, "test": args.max_test}; datasets = {}
    for split in limits:
        datasets[split] = DGTARetroDataset(args.input_dir / f"{split}.model.jsonl", limits[split])
        print(f"{split}: records={len(datasets[split])} invalid={datasets[split].invalid} unsupported_bond_edits={datasets[split].unsupported_bond_edits}", flush=True)
    loaders = {s: DataLoader(datasets[s], batch_size=args.batch_size, shuffle=s == "train", collate_fn=collate, num_workers=0, pin_memory=device.type == "cuda") for s in datasets}
    atom_pos_weight, bond_weights, bond_counts = auxiliary_weights(datasets["train"])
    template_counts = read_template_class_counts(args.input_dir / "train.model.jsonl", classes)
    print(json.dumps({"atom_pos_weight": atom_pos_weight, "bond_class_counts": bond_counts, "bond_class_weights": bond_weights.tolist(), "template_loss": args.template_loss, "logit_adjustment_tau": args.logit_adjustment_tau, "template_frequency_min": int(template_counts.min()), "template_frequency_max": int(template_counts.max())}), flush=True)
    sample = datasets["train"][0][0]
    model = DGTARetroV1(sample["x"].shape[1], sample["edge_attr"].shape[1], args.hidden_dim, args.layers, classes, args.dropout).to(device)
    atom_loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(atom_pos_weight, device=device)); bond_loss_fn = nn.CrossEntropyLoss(weight=bond_weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best = -1.0; best_epoch = 0; history = []
    for epoch in range(1, args.epochs + 1):
        model.train(); running = {"total": 0.0, "template": 0.0, "atom": 0.0, "bond": 0.0, "n": 0}
        for data in loaders["train"]:
            data = {k: v.to(device, non_blocking=True) for k, v in data.items()}; optimizer.zero_grad(set_to_none=True); out = model(data)
            lt = template_training_loss(out["template"], data["y"], template_counts, args.template_loss, args.logit_adjustment_tau); la = atom_loss_fn(out["atom"], data["atom_y"])
            lb = bond_loss_fn(out["bond"], data["bond_y"]) if data["bond_y"].numel() else lt.new_zeros(())
            loss = lt + args.lambda_atom * la + args.lambda_bond * lb; loss.backward(); optimizer.step(); n = len(data["y"])
            for key, val in (("total", loss), ("template", lt), ("atom", la), ("bond", lb)): running[key] += float(val) * n
            running["n"] += n
        val = evaluate(model, loaders["validation"], device, atom_loss_fn, bond_loss_fn)
        rec = {"epoch": epoch, **{f"train_{k}_loss": running[k] / running["n"] for k in ("total", "template", "atom", "bond")}, **{f"val_{k}": v for k, v in val.items()}}
        history.append(rec); print(json.dumps(rec), flush=True)
        if val["top1"] > best:
            best, best_epoch = val["top1"], epoch
            torch.save({"model": model.state_dict(), "config": vars(args), "in_dim": sample["x"].shape[1], "edge_dim": sample["edge_attr"].shape[1], "classes": classes}, args.output_dir / "best.pt")
    checkpoint = torch.load(args.output_dir / "best.pt", map_location=device, weights_only=False); model.load_state_dict(checkpoint["model"])
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    validation_metrics = evaluate(model, loaders["validation"], device, atom_loss_fn, bond_loss_fn)
    calibrated_atom_threshold = validation_metrics["atom_center_oracle_best_f1_threshold"]
    test_metrics = evaluate(model, loaders["test"], device, atom_loss_fn, bond_loss_fn, atom_threshold=calibrated_atom_threshold)
    result = {"model": "DGTA-Retro-v1", "device": str(device), "n_classes": classes, "best_epoch": best_epoch, "best_validation": validation_metrics, "test": test_metrics, "calibration": {"atom_center_threshold_selected_on_validation": calibrated_atom_threshold}, "auxiliary_label_stats": {"atom_pos_weight": atom_pos_weight, "bond_class_counts": bond_counts, "bond_class_weights": bond_weights.tolist(), "template_class_count_min": int(template_counts.min()), "template_class_count_max": int(template_counts.max())}, "history": history, "config": config}
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8"); print(json.dumps({"best_epoch": best_epoch, "validation": result["best_validation"], "test": result["test"]}, indent=2), flush=True)


if __name__ == "__main__": main()
