#!/usr/bin/env python
"""Pure-PyTorch GINE product-graph -> retrosynthesis-template classifier.

This implementation avoids a torch-geometric dependency so it can run in the
existing deepseek-ft environment. It uses atom/bond features from RDKit,
directed message passing, and mean+max graph pooling.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from rdkit import Chem
from torch import nn
from torch.utils.data import DataLoader, Dataset


ATOM_NUMS = [1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53]
HYB = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2,
       Chem.HybridizationType.SP3, Chem.HybridizationType.SP3D,
       Chem.HybridizationType.SP3D2]
BOND_TYPES = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE,
              Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]


def one_hot(value, choices):
    return [float(value == c) for c in choices] + [float(value not in choices)]


def mol_to_graph(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    feats = []
    for atom in mol.GetAtoms():
        f = one_hot(atom.GetAtomicNum(), ATOM_NUMS)
        f += one_hot(atom.GetDegree(), list(range(6)))
        f += one_hot(atom.GetFormalCharge(), [-2, -1, 0, 1, 2])
        f += [float(atom.GetIsAromatic()), float(atom.IsInRing())]
        f += one_hot(atom.GetHybridization(), HYB)
        f += one_hot(atom.GetTotalNumHs(), list(range(5)))
        feats.append(f)
    src, dst, eattr = [], [], []
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        ef = one_hot(bond.GetBondType(), BOND_TYPES) + [float(bond.GetIsAromatic())]
        src += [a, b]; dst += [b, a]; eattr += [ef, ef]
    if not src:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 6), dtype=torch.float32)
    else:
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_attr = torch.tensor(eattr, dtype=torch.float32)
    return {"x": torch.tensor(feats, dtype=torch.float32),
            "edge_index": edge_index, "edge_attr": edge_attr}


class GraphDataset(Dataset):
    def __init__(self, path: Path, max_records=None, allow_unseen_labels=False):
        self.graphs, self.labels, self.freqs = [], [], []
        with path.open(encoding="utf-8") as f:
            for line in f:
                if max_records is not None and len(self.labels) >= max_records:
                    break
                if not line.strip():
                    continue
                row = json.loads(line)
                y = int(row.get("template_index", -1))
                graph = mol_to_graph(row.get("product_smiles", ""))
                if graph is not None and (y >= 0 or allow_unseen_labels):
                    self.graphs.append(graph); self.labels.append(y)
                    self.freqs.append(int(row.get("full_train_template_frequency", 0)))
        if not self.labels:
            raise RuntimeError(f"No valid records in {path}")

    def __len__(self): return len(self.labels)
    def __getitem__(self, i): return self.graphs[i], self.labels[i]


def collate(batch):
    xs, eis, eas, batches, ys = [], [], [], [], []
    offset = 0
    for gi, (g, y) in enumerate(batch):
        n = g["x"].shape[0]
        xs.append(g["x"]); ys.append(y)
        if g["edge_index"].shape[1]:
            eis.append(g["edge_index"] + offset); eas.append(g["edge_attr"])
        batches.append(torch.full((n,), gi, dtype=torch.long)); offset += n
    return {"x": torch.cat(xs), "edge_index": torch.cat(eis, dim=1) if eis else torch.empty((2, 0), dtype=torch.long),
            "edge_attr": torch.cat(eas) if eas else torch.empty((0, 6), dtype=torch.float32),
            "batch": torch.cat(batches), "y": torch.tensor(ys, dtype=torch.long)}


class GINEBlock(nn.Module):
    def __init__(self, dim, edge_dim, dropout):
        super().__init__()
        self.node = nn.Linear(dim, dim)
        self.edge = nn.Linear(edge_dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, edge_index, edge_attr):
        if edge_index.shape[1]:
            src, dst = edge_index
            msg = torch.relu(self.node(h[src]) + self.edge(edge_attr))
            agg = torch.zeros_like(h)
            agg.index_add_(0, dst, msg)
        else:
            agg = torch.zeros_like(h)
        return self.norm(h + self.dropout(self.mlp(agg)))


class GINEClassifier(nn.Module):
    def __init__(self, in_dim, edge_dim, hidden, layers, classes, dropout):
        super().__init__()
        self.atom = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList([GINEBlock(hidden, edge_dim, dropout) for _ in range(layers)])
        self.head = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, classes))

    def forward(self, batch):
        h = torch.relu(self.atom(batch["x"]))
        for block in self.blocks:
            h = block(h, batch["edge_index"], batch["edge_attr"])
        b, ngraphs = batch["batch"], int(batch["y"].shape[0])
        mean = torch.zeros((ngraphs, h.shape[1]), device=h.device).index_add_(0, b, h)
        counts = torch.bincount(b, minlength=ngraphs).clamp_min(1).to(h.dtype).unsqueeze(1)
        mean = mean / counts
        mx = torch.full_like(mean, -1e9)
        for i in range(ngraphs): mx[i] = h[b == i].max(dim=0).values
        return self.head(torch.cat([mean, mx], dim=1))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval(); total = 0; correct = {1: 0, 5: 0, 10: 0}; loss_sum = 0.0; criterion = nn.CrossEntropyLoss()
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(batch); y = batch["y"]
        loss_sum += float(criterion(logits, y)) * len(y); total += len(y)
        pred = logits.topk(10, dim=1).indices
        for k in correct: correct[k] += (pred[:, :k] == y[:, None]).any(dim=1).sum().item()
    return {"loss": loss_sum / max(total, 1), **{f"top{k}": correct[k] / max(total, 1) for k in correct}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, required=True); ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--hidden-dim", type=int, default=256); ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.15); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-5); ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--max-validation", type=int, default=None); ap.add_argument("--max-test", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args(); random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda"); args.output_dir.mkdir(parents=True, exist_ok=True)
    vocab = sum(1 for _ in (args.input_dir / "template_vocab.jsonl").open(encoding="utf-8"))
    ds = {}; limits = {"train": args.max_train, "validation": args.max_validation, "test": args.max_test}
    for name in ("train", "validation", "test"):
        ds[name] = GraphDataset(args.input_dir / f"{name}.model.jsonl", limits[name]); print(f"{name}: records={len(ds[name])}", flush=True)
    loaders = {n: DataLoader(ds[n], batch_size=args.batch_size, shuffle=n == "train", collate_fn=collate, num_workers=0, pin_memory=device.type == "cuda") for n in ds}
    sample = ds["train"][0][0]; model = GINEClassifier(sample["x"].shape[1], sample["edge_attr"].shape[1], args.hidden_dim, args.layers, vocab, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay); criterion = nn.CrossEntropyLoss(); best, best_epoch, history = -1.0, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train(); run = seen = 0
        for batch in loaders["train"]:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}; opt.zero_grad(set_to_none=True)
            loss = criterion(model(batch), batch["y"]); loss.backward(); opt.step(); run += float(loss) * len(batch["y"]); seen += len(batch["y"])
        val = evaluate(model, loaders["validation"], device); rec = {"epoch": epoch, "train_loss": run / max(seen, 1), **{f"val_{k}": v for k, v in val.items()}}; history.append(rec); print(json.dumps(rec), flush=True)
        if val["top1"] > best:
            best, best_epoch = val["top1"], epoch; torch.save({"model": model.state_dict(), "config": vars(args), "in_dim": sample["x"].shape[1], "edge_dim": sample["edge_attr"].shape[1], "vocab": vocab}, args.output_dir / "best.pt")
    ckpt = torch.load(args.output_dir / "best.pt", map_location=device, weights_only=False); model.load_state_dict(ckpt["model"])
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}; result = {"device": str(device), "n_classes": vocab, "best_epoch": best_epoch, "best_validation": evaluate(model, loaders["validation"], device), "test": evaluate(model, loaders["test"], device), "history": history, "config": config}
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8"); print(json.dumps(result["test"], indent=2), flush=True)


if __name__ == "__main__": main()
