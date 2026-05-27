"""Aggregate results and produce plots + text summary.

Output layout:
  results/
    data/         — per-run .jsonl (written by train.py)
    plots/        — PNG learning curves
    summary.txt   — human-readable table

Usage:
    uv run python plot_results.py
    uv run python plot_results.py --best-lr-only
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

STEPS_PER_EPOCH = 391  # ceil(50000 / 128)


def _fill_step_elapsed(records: list[dict]) -> list[dict]:
    """Back-fill step/elapsed_s for old records that predate those fields."""
    out = []
    for r in records:
        r = dict(r)
        if "step" not in r:
            r["step"] = r["epoch"] * STEPS_PER_EPOCH
        if "elapsed_s" not in r:
            # ms_per_step is the cumulative average up to this epoch, so:
            # total_step_time = ms_per_step * total_steps / 1000
            r["elapsed_s"] = r["ms_per_step"] * r["step"] / 1000
        out.append(r)
    return out


def load_results(results_dir: str = "results") -> dict:
    """Returns {optimizer -> {lr -> [list of epoch-record lists, one per seed]}}"""
    data = defaultdict(lambda: defaultdict(list))
    data_path = Path(results_dir) / "data"
    if not data_path.exists():
        return data
    for path in sorted(data_path.glob("*.jsonl")):
        stem = path.stem
        parts = stem.split("_")
        opt = parts[0]
        lr = float(parts[1].replace("lr", ""))
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if records:
            data[opt][lr].append(_fill_step_elapsed(records))
    return data


def best_lr(data: dict, metric: str, optimizer: str) -> float:
    best_val, best_lr_ = -1, None
    for lr, runs in data[optimizer].items():
        final_vals = [r[-1][metric] for r in runs]
        mean = np.mean(final_vals)
        if mean > best_val:
            best_val, best_lr_ = mean, lr
    return best_lr_


def _plot_curve(ax, runs: list, x_key: str, y_key: str, label: str, color: str):
    """Plot mean ± std band across seeds for a single (optimizer, lr) config."""
    min_len = min(len(r) for r in runs)
    xs = np.array([[r[x_key] for r in run[:min_len]] for run in runs])
    ys = np.array([[r[y_key] for r in run[:min_len]] for run in runs])
    x_mean = xs.mean(0)
    y_mean = ys.mean(0)
    y_std = ys.std(0)
    ax.plot(x_mean, y_mean, label=label, color=color)
    ax.fill_between(x_mean, y_mean - y_std, y_mean + y_std, alpha=0.15, color=color)


def plot(metric: str, best_lr_only: bool, results_dir: str):
    data = load_results(results_dir)
    if not data:
        print("No results found in", results_dir)
        return

    plots_dir = Path(results_dir) / "plots"
    plots_dir.mkdir(exist_ok=True)
    colors = {"adam": "#1f77b4", "adamw": "#ff7f0e", "muon": "#2ca02c"}

    x_axes = [
        ("epoch",     "Epoch"),
        ("step",      "Steps"),
        ("elapsed_s", "Wall-clock time (s)"),
    ]

    for x_key, x_label in x_axes:
        fig, ax = plt.subplots(figsize=(9, 5))
        for opt in sorted(data):
            lrs_to_plot = [best_lr(data, metric, opt)] if best_lr_only else sorted(data[opt])
            for lr in lrs_to_plot:
                runs = data[opt][lr]
                label = opt if best_lr_only else f"{opt} lr={lr:.0e}"
                _plot_curve(ax, runs, x_key, metric, label, colors.get(opt))

        ax.set_xlabel(x_label)
        ax.set_ylabel(metric.replace("_", " "))
        if "loss" in metric:
            ax.set_yscale("log")
        title = f"CIFAR-10 ResNet-18 — {metric} vs {x_label}"
        if best_lr_only:
            title += " (best LR, mean ± std)"
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(True, which="both", alpha=0.3)
        plt.tight_layout()

        suffix = "_bestlr" if best_lr_only else "_alllrs"
        fname = f"{metric}_vs_{x_key}{suffix}.png"
        out = plots_dir / fname
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"Plot saved: {out}")


def write_summary(results_dir: str = "results"):
    data = load_results(results_dir)
    if not data:
        print("No results found.")
        return

    col = "{:<10} {:<10} {:>5} {:>14} {:>12} {:>10} {:>12}"
    header = col.format("Optimizer", "LR", "Seeds", "val_acc mean", "val_acc std", "ms/step", "total_s")
    sep = "-" * len(header)
    lines = [header, sep]

    for opt in sorted(data):
        for lr in sorted(data[opt]):
            runs = data[opt][lr]
            accs = [r[-1]["val_acc"] for r in runs]
            ms   = [r[-1]["ms_per_step"] for r in runs]
            secs = [r[-1]["elapsed_s"] for r in runs]
            lines.append(col.format(
                opt, f"{lr:.0e}", len(runs),
                f"{np.mean(accs):.4f}", f"{np.std(accs):.4f}",
                f"{np.mean(ms):.1f}", f"{np.mean(secs):.0f}s",
            ))

    summary_path = Path(results_dir) / "summary.txt"
    summary_path.write_text("\n".join(lines) + "\n")
    print(f"\nSummary saved: {summary_path}\n")
    print("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--metric", default="val_acc", choices=["val_acc", "val_loss", "train_loss"])
    p.add_argument("--best-lr-only", action="store_true")
    p.add_argument("--results-dir", default="results")
    args = p.parse_args()

    write_summary(args.results_dir)
    metrics = [args.metric] if args.metric != "val_acc" else ["val_acc", "val_loss", "train_loss"]
    for metric in metrics:
        for blr in [False, True]:
            plot(metric, blr, args.results_dir)
