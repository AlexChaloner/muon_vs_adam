"""Plots for HP-sweep results.

Output layout:
  {results_dir}/plots/
    {opt}_val_acc_vs_epoch.png   — all configs for one optimizer (linear y)
    {opt}_val_loss_vs_epoch.png  — same, log y
    final_val_acc.png            — horizontal bar chart of final val_acc, grouped by optimizer

Usage:
    uv run python plot_hp_sweep.py --results-dir results/hp_sweep
    uv run python plot_hp_sweep.py --results-dir results/hp_sweep_full
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


BASELINE_TAGS = ("baseline", "orig")


def load(results_dir: str):
    data_dir = Path(results_dir) / "data"
    out = []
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
        out.append(dict(rid=rid, tag=tag, cfg=cfg, records=records))
    return out


def _curves_for_opt(runs, optimizer, metric, log_y, plots_dir):
    matching = [r for r in runs if r["cfg"]["optimizer"] == optimizer]
    if not matching:
        return
    matching.sort(key=lambda r: (0 if r["tag"] in BASELINE_TAGS else 1, r["tag"]))

    fig, ax = plt.subplots(figsize=(10, 6))
    cmap = plt.cm.tab10
    for i, r in enumerate(matching):
        xs = [rec["epoch"] for rec in r["records"]]
        ys = [rec[metric] for rec in r["records"]]
        is_base = r["tag"] in BASELINE_TAGS
        ax.plot(
            xs, ys,
            label=f"{r['tag']} (baseline)" if is_base else r["tag"],
            color="black" if is_base else cmap(i % 10),
            linewidth=2.5 if is_base else 1.5,
            linestyle="--" if is_base else "-",
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel(metric.replace("_", " "))
    if log_y:
        ax.set_yscale("log")
    ax.set_title(f"{optimizer.upper()} — {metric} vs epoch (HP sweep)")
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    out = plots_dir / f"{optimizer}_{metric}_vs_epoch.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


def _final_bars(runs, plots_dir):
    by_opt = {}
    for r in runs:
        by_opt.setdefault(r["cfg"]["optimizer"], []).append(r)

    colors = {"adam": "#1f77b4", "adamw": "#ff7f0e", "muon": "#2ca02c"}
    fig, ax = plt.subplots(figsize=(10, max(5, 0.35 * len(runs))))

    y = 0
    yticks, yticklabels = [], []
    for opt in ("muon", "adamw", "adam"):
        if opt not in by_opt:
            continue
        for r in sorted(by_opt[opt], key=lambda r: r["records"][-1]["val_acc"]):
            acc = r["records"][-1]["val_acc"]
            is_base = r["tag"] in BASELINE_TAGS
            ax.barh(
                y, acc, color=colors[opt], alpha=0.85,
                edgecolor="black" if is_base else "none",
                linewidth=1.5 if is_base else 0,
            )
            ax.text(acc + 0.001, y, f"{acc:.4f}", va="center", fontsize=8)
            yticks.append(y)
            yticklabels.append(f"{opt}: {r['tag']}")
            y += 1
        y += 0.7  # gap between groups

    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels)
    ax.set_xlabel("Final val_acc")
    accs = [r["records"][-1]["val_acc"] for r in runs]
    ax.set_xlim(min(accs) - 0.01, max(accs) + 0.02)
    ax.set_title("Final val_acc per HP config (baseline = outlined bar)")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    out = plots_dir / "final_val_acc.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default="results/hp_sweep")
    args = p.parse_args()

    runs = load(args.results_dir)
    if not runs:
        print(f"No runs found in {args.results_dir}/data/")
        return

    plots_dir = Path(args.results_dir) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    for opt in ("adam", "adamw", "muon"):
        _curves_for_opt(runs, opt, "val_acc", log_y=False, plots_dir=plots_dir)
        _curves_for_opt(runs, opt, "val_loss", log_y=True,  plots_dir=plots_dir)
    _final_bars(runs, plots_dir)


if __name__ == "__main__":
    main()
