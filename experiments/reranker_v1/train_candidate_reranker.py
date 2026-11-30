#!/usr/bin/env python
"""Train a small listwise MLP to select from the dual-branch candidate pool."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch import nn


def rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def seed_everything(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Reranker(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x):
        return self.network(x).squeeze(-1)


def load_records(path: Path):
    records = list(rows(path))
    if not records:
        raise RuntimeError(f"No records in {path}")
    feature_names = sorted(records[0]["candidates"][0]["features"])
    for record in records:
        if not record.get("candidates"):
            raise RuntimeError(f"Empty candidates for {record.get('reaction_id')}")
        for candidate in record["candidates"]:
            if sorted(candidate["features"]) != feature_names:
                raise RuntimeError(
                    f"Feature mismatch for {record.get('reaction_id')}"
                )
    return records, feature_names


def feature_tensor(record: dict, feature_names: list[str]) -> torch.Tensor:
    return torch.tensor(
        [
            [float(candidate["features"][name]) for name in feature_names]
            for candidate in record["candidates"]
        ],
        dtype=torch.float32,
    )


def fit_scaler(records: list[dict], feature_names: list[str]):
    matrix = torch.cat(
        [feature_tensor(record, feature_names) for record in records], dim=0
    )
    mean = matrix.mean(0)
    std = matrix.std(0, unbiased=False)
    std = torch.where(std < 1e-8, torch.ones_like(std), std)
    return mean, std


def groups(metadata: dict):
    names = ["overall"]
    cohort = metadata.get("reranker_cohort")
    if cohort:
        names.append(f"cohort/{cohort}")
    names.append(
        "template/seen"
        if metadata.get("template_seen_in_train_vocab")
        else "template/unseen"
    )
    names.append(
        "edit/exact"
        if metadata.get("predicted_edit_exact")
        else "edit/incorrect"
    )
    return names


def listwise_loss(scores: torch.Tensor, labels: torch.Tensor):
    positive = labels.bool()
    if not positive.any():
        return None
    return torch.logsumexp(scores, dim=0) - torch.logsumexp(scores[positive], dim=0)


@torch.no_grad()
def evaluate(model, records, feature_names, mean, std, device):
    model.eval()
    counts = defaultdict(Counter)
    losses = []
    predictions = []
    for record in records:
        x = ((feature_tensor(record, feature_names) - mean) / std).to(device)
        labels = torch.tensor(
            [candidate["canonical_exact"] for candidate in record["candidates"]],
            dtype=torch.bool,
            device=device,
        )
        scores = model(x)
        loss = listwise_loss(scores, labels)
        if loss is not None:
            losses.append(float(loss))
        chosen_index = int(scores.argmax())
        chosen = record["candidates"][chosen_index]
        edit_top1 = next(
            (
                candidate["canonical_exact"]
                for candidate in record["candidates"]
                if candidate["features"]["edit_rank"] == 1.0
            ),
            False,
        )
        product_top1 = next(
            (
                candidate["canonical_exact"]
                for candidate in record["candidates"]
                if candidate["features"]["product_rank"] == 1.0
            ),
            False,
        )
        for name in groups(record["metadata"]):
            metric = counts[name]
            metric["records"] += 1
            metric["reranker_top1"] += bool(chosen["canonical_exact"])
            metric["oracle"] += bool(record["oracle_reachable"])
            metric["edit_top1"] += bool(edit_top1)
            metric["product_top1"] += bool(product_top1)
            metric["selected_edit_supported"] += "edit" in chosen["sources"]
            metric["selected_product_supported"] += "product" in chosen["sources"]
            metric["selected_cross_branch"] += len(chosen["sources"]) == 2
        predictions.append(
            {
                "reaction_id": record["reaction_id"],
                "selected_canonical": chosen["canonical"],
                "target_canonical": record["target_canonical"],
                "canonical_exact": bool(chosen["canonical_exact"]),
                "score": float(scores[chosen_index]),
                "sources": chosen["sources"],
                "oracle_reachable": bool(record["oracle_reachable"]),
                "metadata": record["metadata"],
            }
        )
    result = {}
    for name, metric in counts.items():
        n = metric["records"]
        result[name] = {
            "counts": dict(metric),
            "rates": {
                key: metric[key] / n
                for key in (
                    "reranker_top1",
                    "oracle",
                    "edit_top1",
                    "product_top1",
                    "selected_edit_supported",
                    "selected_product_supported",
                    "selected_cross_branch",
                )
            },
        }
    return sum(losses) / len(losses) if losses else None, result, predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-features", type=Path, required=True)
    parser.add_argument("--validation-features", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-records", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--report-to", choices=("none", "wandb"), default="wandb")
    parser.add_argument("--wandb-project", default="dgta-retro-v2")
    parser.add_argument("--run-name", default="reranker-v1-listwise-seed42")
    args = parser.parse_args()

    if args.hidden_dim < 2:
        parser.error("--hidden-dim must be at least 2")
    seed_everything(args.seed)
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    train, feature_names = load_records(args.train_features)
    validation, validation_names = load_records(args.validation_features)
    if feature_names != validation_names:
        raise RuntimeError("Train/validation feature schemas differ")

    mean, std = fit_scaler(train, feature_names)
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    model = Reranker(len(feature_names), args.hidden_dim, args.dropout).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    wandb_run = None
    if args.report_to == "wandb":
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.run_name,
            config=config,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = None
    history = []
    stale = 0
    indices = list(range(len(train)))
    for epoch in range(1, args.epochs + 1):
        random.shuffle(indices)
        model.train()
        batch_losses = []
        solvable_records = 0
        optimizer.zero_grad(set_to_none=True)
        pending = 0
        for index in indices:
            record = train[index]
            labels = torch.tensor(
                [candidate["canonical_exact"] for candidate in record["candidates"]],
                dtype=torch.bool,
                device=device,
            )
            if not labels.any():
                continue
            x = ((feature_tensor(record, feature_names) - mean) / std).to(device)
            loss = listwise_loss(model(x), labels)
            (loss / args.batch_records).backward()
            batch_losses.append(float(loss.detach()))
            solvable_records += 1
            pending += 1
            if pending == args.batch_records:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                pending = 0
        if pending:
            scale = args.batch_records / pending
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(scale)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        val_loss, val_groups, val_predictions = evaluate(
            model, validation, feature_names, mean, std, device
        )
        val_top1 = val_groups["overall"]["rates"]["reranker_top1"]
        entry = {
            "epoch": epoch,
            "train_listwise_loss": sum(batch_losses) / len(batch_losses),
            "train_solvable_records": solvable_records,
            "validation_listwise_loss": val_loss,
            "validation_top1": val_top1,
            "validation_oracle": val_groups["overall"]["rates"]["oracle"],
        }
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if wandb_run is not None:
            wandb_run.log(entry, step=epoch)

        improved = best is None or (val_top1, -val_loss) > (
            best["validation_top1"],
            -best["validation_listwise_loss"],
        )
        if improved:
            best = {
                **entry,
                "groups": val_groups,
                "predictions": val_predictions,
            }
            stale = 0
            torch.save(
                {
                    "model": {key: value.cpu() for key, value in model.state_dict().items()},
                    "feature_names": feature_names,
                    "mean": mean,
                    "std": std,
                    "config": config,
                    "best_epoch": epoch,
                    "validation_top1": val_top1,
                },
                args.output_dir / "best.pt",
            )
        else:
            stale += 1
            if stale >= args.patience:
                break

    prediction_path = args.output_dir / "validation_predictions.jsonl"
    with prediction_path.open("w", encoding="utf-8") as stream:
        for row in best.pop("predictions"):
            stream.write(json.dumps(row) + "\n")
    metrics = {
        "model": "candidate-listwise-mlp",
        "device": str(device),
        "train_records": len(train),
        "validation_records": len(validation),
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "best": best,
        "history": history,
        "config": config,
        "test_status": "UNOPENED",
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    if wandb_run is not None:
        wandb_run.summary.update(
            {
                "best_epoch": best["epoch"],
                "best_validation_top1": best["validation_top1"],
                "validation_oracle": best["validation_oracle"],
            }
        )
        wandb_run.finish()
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
