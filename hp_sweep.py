"""Short hyperparameter sweep — 1D variations around each optimizer's baseline.

Baselines (carried forward from the main sweep, fixed at the best LR found):
    AdamW  lr=3e-4  beta1=0.9   beta2=0.999  wd=0.01
    Adam   lr=3e-4  beta1=0.9   beta2=0.999  wd=0.01
    Muon   lr=1e-2  momentum=0.95  inner_wd=0.01

Each job changes ONE knob from the baseline so we can attribute effects.

Output: results/hp_sweep/data/{run_id}.jsonl + .config.json

Usage:
    uv run python hp_sweep.py
    uv run python hp_sweep.py --dry-run
"""

import argparse
import subprocess
import sys
from pathlib import Path


EPOCHS = 15
SCHEDULE_EPOCHS = 100  # Pretend cosine is over 100 epochs so LR stays high during truncated training.
BATCH_SIZE = 128
SEED = 0
RESULTS_DIR = "results/hp_sweep"


# Each job is the baseline plus one perturbation. The perturbation key/value
# go into the run_id so it's human-readable and grouped on inspection.
BASELINES = {
    "adamw": dict(lr=3e-4, beta1=0.9, beta2=0.999, wd=0.01),
    "adam":  dict(lr=3e-4, beta1=0.9, beta2=0.999, wd=0.01),
    "muon":  dict(lr=1e-2, muon_momentum=0.95, muon_inner_wd=0.01),
}


def jobs():
    out = []

    # Baselines themselves (so the sweep table includes the reference points).
    for opt in ("adamw", "adam", "muon"):
        out.append(dict(optimizer=opt, tag="baseline", **BASELINES[opt]))

    # AdamW: weight_decay sweep
    for wd in (0.0, 5e-4, 5e-3, 5e-2):
        cfg = dict(BASELINES["adamw"]); cfg["wd"] = wd
        out.append(dict(optimizer="adamw", tag=f"wd{wd:.0e}", **cfg))

    # AdamW: beta2 sweep
    for b2 in (0.95, 0.99):
        cfg = dict(BASELINES["adamw"]); cfg["beta2"] = b2
        out.append(dict(optimizer="adamw", tag=f"b2_{b2}", **cfg))

    # AdamW: beta1 sweep
    for b1 in (0.95,):
        cfg = dict(BASELINES["adamw"]); cfg["beta1"] = b1
        out.append(dict(optimizer="adamw", tag=f"b1_{b1}", **cfg))

    # Adam: beta2 sweep
    for b2 in (0.95, 0.99):
        cfg = dict(BASELINES["adam"]); cfg["beta2"] = b2
        out.append(dict(optimizer="adam", tag=f"b2_{b2}", **cfg))

    # Adam: weight_decay sweep
    for wd in (0.0, 1e-4):
        cfg = dict(BASELINES["adam"]); cfg["wd"] = wd
        out.append(dict(optimizer="adam", tag=f"wd{wd:.0e}", **cfg))

    # Muon: momentum sweep
    for m in (0.9, 0.98):
        cfg = dict(BASELINES["muon"]); cfg["muon_momentum"] = m
        out.append(dict(optimizer="muon", tag=f"mom{m}", **cfg))

    # Muon: inner_wd sweep
    for iwd in (0.0, 5e-4):
        cfg = dict(BASELINES["muon"]); cfg["muon_inner_wd"] = iwd
        out.append(dict(optimizer="muon", tag=f"iwd{iwd:.0e}", **cfg))

    return out


def run_id_for(job: dict) -> str:
    return f"{job['optimizer']}_{job['tag']}_seed{SEED}"


def is_complete(job: dict) -> bool:
    rid = run_id_for(job)
    path = Path(RESULTS_DIR) / "data" / f"{rid}.jsonl"
    if not path.exists():
        return False
    return sum(1 for _ in path.open()) >= EPOCHS


def run_one(job: dict, dry_run: bool):
    rid = run_id_for(job)
    if is_complete(job):
        print(f"Skipping (complete): {rid}")
        return False

    cmd = [
        sys.executable, "train.py",
        "--optimizer", job["optimizer"],
        "--lr", str(job["lr"]),
        "--seed", str(SEED),
        "--epochs", str(EPOCHS),
        "--schedule-epochs", str(SCHEDULE_EPOCHS),
        "--batch-size", str(BATCH_SIZE),
        "--results-dir", RESULTS_DIR,
        "--run-id", rid,
    ]
    if job["optimizer"] in ("adam", "adamw"):
        cmd += [
            "--weight-decay", str(job["wd"]),
            "--beta1", str(job["beta1"]),
            "--beta2", str(job["beta2"]),
        ]
    else:  # muon
        cmd += [
            "--muon-momentum", str(job["muon_momentum"]),
            "--muon-inner-wd", str(job["muon_inner_wd"]),
        ]

    print(f"\n>>> {rid}")
    print(" ".join(cmd))
    if not dry_run:
        subprocess.run(cmd, check=True)
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    js = jobs()
    print(f"{len(js)} jobs in HP sweep ({EPOCHS} epochs each)")
    for job in js:
        run_one(job, args.dry_run)

    # Summarize at the end.
    if not args.dry_run:
        print("\n>>> Generating HP sweep summary")
        subprocess.run(
            [sys.executable, "summarize_hp_sweep.py", "--results-dir", RESULTS_DIR],
            check=False,
        )


if __name__ == "__main__":
    main()
