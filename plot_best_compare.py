"""Compare the best HP-tuned config of each optimizer on a single loss plot.

Reads from results/hp_sweep_full/data/ — picks the highest-final-val_acc run
per optimizer and overlays their val_loss curves on a log-y axis.

Output: results/hp_sweep_full/plots/best_val_loss_compare.png
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load_runs(results_dir: str):
    data_dir = Path(results_dir) / "data"
    runs = []
    for cfg_path in sorted(data_dir.glob("*.config.json")):
        rid = cfg_path.stem.replace(".config", "")
        jsonl = data_dir / f"{rid}.jsonl"
        if not jsonl.exists():
            continue
        cfg = json.loads(cfg_path.read_text())
        records = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
        if not records:
            continue
        parts = rid.split("_")
        tag = "_".join(parts[1:-1]) if (len(parts) >= 3 and parts[-1].startswith("seed")) else "?"
        runs.append(dict(rid=rid, tag=tag, cfg=cfg, records=records))
    return runs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default="results/hp_sweep_full")
    p.add_argument("--metric", default="val_loss",
                   choices=["val_loss", "train_loss", "val_acc"])
    args = p.parse_args()

    runs = load_runs(args.results_dir)
    if not runs:
        print(f"No runs found in {args.results_dir}/data/")
        return

    # Pick best run per optimizer by final val_acc.
    best = {}
    for r in runs:
        opt = r["cfg"]["optimizer"]
        final_acc = r["records"][-1]["val_acc"]
        if opt not in best or final_acc > best[opt]["records"][-1]["val_acc"]:
            best[opt] = r

    colors = {"adam": "#1f77b4", "adamw": "#ff7f0e", "muon": "#2ca02c"}
    fig, ax = plt.subplots(figsize=(10, 6))

    for opt in ("adam", "adamw", "muon"):
        if opt not in best:
            continue
        r = best[opt]
        xs = [rec["epoch"] for rec in r["records"]]
        ys = [rec[args.metric] for rec in r["records"]]
        final_acc = r["records"][-1]["val_acc"]
        label = f"{opt} ({r['tag']}) — val_acc={final_acc:.4f}"
        ax.plot(xs, ys, label=label, color=colors[opt], linewidth=2)

    ax.set_xlabel("Epoch")
    ax.set_ylabel(args.metric.replace("_", " "))
    if "loss" in args.metric:
        ax.set_yscale("log")
    ax.set_title("Best HP-tuned config per optimizer")
    ax.legend(fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()

    plots_dir = Path(args.results_dir) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    out = plots_dir / f"best_{args.metric}_compare.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
