"""Training loop for a single run.

Usage:
    uv run python train.py --optimizer muon --lr 0.02 --seed 0
    uv run python train.py --optimizer adamw --lr 1e-3 --seed 0
    uv run python train.py --optimizer adam --lr 1e-3 --seed 0
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

from data import get_cifar10_loaders
from models import get_muon_param_groups, resnet18_cifar
from muon import Muon


def make_optimizer(
    name: str,
    model: nn.Module,
    lr: float,
    wd: float,
    beta1: float,
    beta2: float,
    muon_momentum: float,
    muon_inner_wd: float,
):
    if name == "muon":
        muon_params, adamw_params = get_muon_param_groups(model)
        return Muon(
            muon_params=muon_params,
            lr=lr,
            momentum=muon_momentum,
            nesterov=True,
            ns_steps=5,
            adamw_params=adamw_params,
            adamw_lr=3e-4,
            adamw_wd=muon_inner_wd,
        )
    elif name == "adamw":
        return torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=wd, betas=(beta1, beta2)
        )
    elif name == "adam":
        return torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=wd, betas=(beta1, beta2)
        )
    else:
        raise ValueError(f"Unknown optimizer: {name}")


@torch.no_grad()
def evaluate(model: nn.Module, loader, device, criterion) -> tuple[float, float]:
    model.eval()
    correct = total = 0
    total_loss = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        total += len(y)
    model.train()
    return correct / total, total_loss / total


def train(
    optimizer_name: str,
    lr: float,
    seed: int,
    epochs: int,
    batch_size: int,
    weight_decay: float,
    beta1: float,
    beta2: float,
    muon_momentum: float,
    muon_inner_wd: float,
    results_dir: str,
    device: str,
    schedule_epochs: int | None = None,
    run_id: str | None = None,
):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    dev = torch.device(device)
    train_loader, val_loader = get_cifar10_loaders(batch_size=batch_size)

    model = resnet18_cifar().to(dev)
    optimizer = make_optimizer(
        optimizer_name, model, lr, weight_decay,
        beta1=beta1, beta2=beta2,
        muon_momentum=muon_momentum, muon_inner_wd=muon_inner_wd,
    )

    # Cosine LR schedule — same shape for all optimizers for fairness.
    # Muon's inner AdamW LR is fixed; only the outer Muon LR is scheduled.
    # T_max may exceed `epochs` (training stops early on the cosine curve).
    t_max = schedule_epochs if schedule_epochs is not None else epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max)
    criterion = nn.CrossEntropyLoss()

    if run_id is None:
        run_id = f"{optimizer_name}_lr{lr:.0e}_seed{seed}"
    data_dir = Path(results_dir) / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    out_path = data_dir / f"{run_id}.jsonl"

    config = dict(
        optimizer=optimizer_name, lr=lr, seed=seed,
        epochs=epochs, schedule_epochs=t_max, batch_size=batch_size,
        weight_decay=weight_decay, beta1=beta1, beta2=beta2,
        muon_momentum=muon_momentum, muon_inner_wd=muon_inner_wd,
    )
    (data_dir / f"{run_id}.config.json").write_text(json.dumps(config, indent=2))

    records = []
    total_train_time = 0.0
    total_steps = 0

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        t_epoch_start = time.perf_counter()
        for x, y in tqdm(train_loader, desc=f"[{run_id}] epoch {epoch}", leave=False):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_steps += 1
            epoch_loss += loss.item()
            n_batches += 1
        torch.cuda.synchronize()
        total_train_time += time.perf_counter() - t_epoch_start

        scheduler.step()
        val_acc, val_loss = evaluate(model, val_loader, dev, criterion)
        avg_loss = epoch_loss / n_batches
        ms_per_step = 1000 * total_train_time / total_steps

        record = dict(
            epoch=epoch,
            step=total_steps,
            elapsed_s=round(total_train_time, 3),
            train_loss=round(avg_loss, 5),
            val_loss=round(val_loss, 5),
            val_acc=round(val_acc, 5),
            ms_per_step=round(ms_per_step, 3),
            lr=scheduler.get_last_lr()[0],
        )
        records.append(record)
        print(f"epoch {epoch:3d} | loss {avg_loss:.4f} | val_loss {val_loss:.4f} | val_acc {val_acc:.4f} | {ms_per_step:.1f} ms/step")

        with open(out_path, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

    print(f"Run data saved to {out_path}")
    return records


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--optimizer", choices=["adam", "adamw", "muon"], required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.999)
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument("--muon-inner-wd", type=float, default=0.01)
    p.add_argument("--schedule-epochs", type=int, default=None,
                   help="T_max for cosine LR schedule. Defaults to --epochs. "
                        "Set higher to keep LR closer to peak when truncating training.")
    p.add_argument("--run-id", default=None,
                   help="Override default run_id (used for HP sweeps).")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        optimizer_name=args.optimizer,
        lr=args.lr,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        weight_decay=args.weight_decay,
        beta1=args.beta1,
        beta2=args.beta2,
        muon_momentum=args.muon_momentum,
        muon_inner_wd=args.muon_inner_wd,
        results_dir=args.results_dir,
        device=args.device,
        schedule_epochs=args.schedule_epochs,
        run_id=args.run_id,
    )
