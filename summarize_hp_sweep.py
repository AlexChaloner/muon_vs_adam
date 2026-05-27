"""Tabulate HP-sweep results.

Reads {run_id}.config.json + {run_id}.jsonl from results/hp_sweep/data/,
groups by optimizer, sorts by final val_acc within each group, and shows
the delta vs the baseline run for that optimizer.

Also invokes plot_hp_sweep.py at the end to refresh plots.

Usage:
    uv run python summarize_hp_sweep.py
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def load(results_dir: str):
    data_dir = Path(results_dir) / "data"
    rows = []
    for cfg_path in sorted(data_dir.glob("*.config.json")):
        rid = cfg_path.stem.replace(".config", "")
        jsonl = data_dir / f"{rid}.jsonl"
        if not jsonl.exists():
            continue
        cfg = json.loads(cfg_path.read_text())
        records = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
        if not records:
            continue
        last = records[-1]
        # Pull the "tag" component out of the run_id when present (between optimizer and seed).
        # run_id format: {opt}_{tag}_seed{n}, but baseline runs from main sweep use {opt}_lr{lr}_seed{n}.
        tag = "?"
        parts = rid.split("_")
        if len(parts) >= 3 and parts[-1].startswith("seed"):
            tag = "_".join(parts[1:-1])
        rows.append(dict(
            run_id=rid, tag=tag, optimizer=cfg["optimizer"],
            lr=cfg["lr"], beta1=cfg["beta1"], beta2=cfg["beta2"],
            wd=cfg["weight_decay"],
            mom=cfg["muon_momentum"], iwd=cfg["muon_inner_wd"],
            val_acc=last["val_acc"], val_loss=last["val_loss"],
            train_loss=last["train_loss"],
            epochs=last["epoch"],
        ))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default="results/hp_sweep")
    args = p.parse_args()

    rows = load(args.results_dir)
    if not rows:
        print(f"No runs found in {args.results_dir}/data/")
        return

    # Group by optimizer
    by_opt = {}
    for r in rows:
        by_opt.setdefault(r["optimizer"], []).append(r)

    out_lines = []
    for opt in ("adamw", "adam", "muon"):
        if opt not in by_opt:
            continue
        runs = by_opt[opt]
        baseline = next((r for r in runs if r["tag"] in ("baseline", "orig")), None)
        base_acc = baseline["val_acc"] if baseline else None

        runs.sort(key=lambda r: -r["val_acc"])
        out_lines.append(f"\n=== {opt.upper()} (sorted by val_acc, {runs[0]['epochs']} epochs) ===")
        if opt == "muon":
            header = f"{'tag':<14} {'mom':>5} {'iwd':>10} {'val_acc':>8} {'Δ_acc':>8} {'val_loss':>9}"
        else:
            header = f"{'tag':<14} {'b1':>5} {'b2':>6} {'wd':>10} {'val_acc':>8} {'Δ_acc':>8} {'val_loss':>9}"
        out_lines.append(header)
        out_lines.append("-" * len(header))
        for r in runs:
            delta = (r["val_acc"] - base_acc) if base_acc is not None else 0.0
            star = "  <- baseline" if r["tag"] in ("baseline", "orig") else ""
            if opt == "muon":
                out_lines.append(
                    f"{r['tag']:<14} {r['mom']:>5} {r['iwd']:>10.0e} "
                    f"{r['val_acc']:>8.4f} {delta:>+8.4f} {r['val_loss']:>9.4f}{star}"
                )
            else:
                out_lines.append(
                    f"{r['tag']:<14} {r['beta1']:>5} {r['beta2']:>6} {r['wd']:>10.0e} "
                    f"{r['val_acc']:>8.4f} {delta:>+8.4f} {r['val_loss']:>9.4f}{star}"
                )

    text = "\n".join(out_lines)
    print(text)
    out_path = Path(args.results_dir) / "summary.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text + "\n")
    print(f"\nSaved to {out_path}")

    # Refresh plots.
    print("\nGenerating HP-sweep plots...")
    subprocess.run(
        [sys.executable, "plot_hp_sweep.py", "--results-dir", args.results_dir],
        check=False,
    )


if __name__ == "__main__":
    main()
