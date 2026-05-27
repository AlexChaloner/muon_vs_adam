"""Run the full comparison experiment.

Sweeps over a small LR grid for each optimizer, 3 seeds each.
Results land in ./results/ as .jsonl files (one file per run).

Usage:
    uv run python run_experiment.py               # full sweep
    uv run python run_experiment.py --dry-run     # print jobs, don't run
    uv run python run_experiment.py --optimizer muon  # single optimizer
"""

import argparse
import subprocess
import sys
from itertools import product
from pathlib import Path


# LR grids chosen so each optimizer can find its sweet spot.
# Muon typically works 10-50x higher LR than Adam/AdamW.
LR_GRIDS = {
    "adam":  [3e-4, 1e-3, 3e-3],
    "adamw": [3e-4, 1e-3, 3e-3],
    "muon":  [3e-3, 1e-2, 3e-2],
}

# Run Muon first (it's the optimizer of interest), then AdamW, then Adam.
ORDER = ["muon", "adamw", "adam"]
SEEDS = [0]
EPOCHS = 100
BATCH_SIZE = 128


def build_jobs(optimizer_filter=None):
    jobs = []
    optimizers = [optimizer_filter] if optimizer_filter else ORDER
    for opt in optimizers:
        for lr, seed in product(LR_GRIDS[opt], SEEDS):
            jobs.append(dict(optimizer=opt, lr=lr, seed=seed))
    return jobs


def is_complete(job: dict, results_dir: str) -> bool:
    """A run is complete if its .jsonl exists and has >= EPOCHS lines."""
    run_id = f"{job['optimizer']}_lr{job['lr']:.0e}_seed{job['seed']}"
    path = Path(results_dir) / "data" / f"{run_id}.jsonl"
    if not path.exists():
        return False
    return sum(1 for _ in path.open()) >= EPOCHS


def run_job(job: dict, dry_run: bool = False, results_dir: str = "results"):
    if is_complete(job, results_dir):
        print(f"Skipping (already complete): {job['optimizer']} lr={job['lr']:.0e} seed={job['seed']}")
        return False
    cmd = [
        sys.executable, "train.py",
        "--optimizer", job["optimizer"],
        "--lr", str(job["lr"]),
        "--seed", str(job["seed"]),
        "--epochs", str(EPOCHS),
        "--batch-size", str(BATCH_SIZE),
        "--results-dir", results_dir,
    ]
    print("Running:", " ".join(cmd))
    if not dry_run:
        subprocess.run(cmd, check=True)
    return True


def regenerate_plots(results_dir: str):
    """Re-run plot_results.py to refresh plots and summary after each run."""
    print(">>> Regenerating plots and summary")
    subprocess.run(
        [sys.executable, "plot_results.py", "--results-dir", results_dir],
        check=False,  # don't crash the sweep if plotting fails
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--optimizer", choices=["adam", "adamw", "muon"])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--results-dir", default="results")
    args = p.parse_args()

    jobs = build_jobs(args.optimizer)
    print(f"{len(jobs)} jobs queued")
    for job in jobs:
        ran = run_job(job, dry_run=args.dry_run, results_dir=args.results_dir)
        if ran and not args.dry_run:
            regenerate_plots(args.results_dir)


if __name__ == "__main__":
    main()
