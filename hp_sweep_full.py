"""Full 100-epoch hyperparameter sweep, informed by the 15-epoch sweep.

Runs into results/hp_sweep_full/. Baselines re-run in the new dir so the
output table is self-contained.

Cosine LR schedule uses T_max=epochs (the standard, full-decay schedule).

Job design rationale:
- AdamW: skip wd sweep (flat at 15ep). Focus on betas, including combined.
- Adam: wd is dominant. Try wd ∈ {0.01, 0, 1e-4} + a combined wd=0+b2=0.95.
- Muon: robust at 15ep. Try momentum=0.99 extreme, iwd ∈ {0, 5e-4}, combined.

Usage:
    uv run python hp_sweep_full.py
    uv run python hp_sweep_full.py --dry-run
"""

import argparse
import subprocess
import sys
from pathlib import Path


EPOCHS = 100
SCHEDULE_EPOCHS = 100  # standard full-decay cosine
BATCH_SIZE = 128
SEED = 0
RESULTS_DIR = "results/hp_sweep_full"


BASELINES = {
    "adamw": dict(lr=3e-4, beta1=0.9, beta2=0.999, wd=0.01),
    "adam":  dict(lr=3e-4, beta1=0.9, beta2=0.999, wd=0.01),
    "muon":  dict(lr=1e-2, muon_momentum=0.95, muon_inner_wd=0.01),
}


def jobs():
    out = []

    # --- Baselines (so the table is self-contained) ---
    out.append(dict(optimizer="adamw", tag="orig",         **BASELINES["adamw"]))
    out.append(dict(optimizer="adam",  tag="orig",         **BASELINES["adam"]))
    out.append(dict(optimizer="muon",  tag="orig",         **BASELINES["muon"]))

    # --- Adam: wd is the dominant axis ---
    cfg = dict(BASELINES["adam"]); cfg["wd"] = 0.0
    out.append(dict(optimizer="adam", tag="wd0", **cfg))

    cfg = dict(BASELINES["adam"]); cfg["wd"] = 1e-4
    out.append(dict(optimizer="adam", tag="wd1e-04", **cfg))

    cfg = dict(BASELINES["adam"]); cfg["wd"] = 0.0; cfg["beta2"] = 0.95
    out.append(dict(optimizer="adam", tag="wd0_b2_0.95", **cfg))

    # --- AdamW: betas are the productive axes ---
    cfg = dict(BASELINES["adamw"]); cfg["beta1"] = 0.95
    out.append(dict(optimizer="adamw", tag="b1_0.95", **cfg))

    cfg = dict(BASELINES["adamw"]); cfg["beta2"] = 0.99
    out.append(dict(optimizer="adamw", tag="b2_0.99", **cfg))

    cfg = dict(BASELINES["adamw"]); cfg["beta1"] = 0.95; cfg["beta2"] = 0.99
    out.append(dict(optimizer="adamw", tag="b1_0.95_b2_0.99", **cfg))

    cfg = dict(BASELINES["adamw"]); cfg["beta1"] = 0.95; cfg["beta2"] = 0.95
    out.append(dict(optimizer="adamw", tag="b1_0.95_b2_0.95", **cfg))

    # --- Muon: extremes + combined ---
    cfg = dict(BASELINES["muon"]); cfg["muon_momentum"] = 0.99
    out.append(dict(optimizer="muon", tag="mom0.99", **cfg))

    cfg = dict(BASELINES["muon"]); cfg["muon_inner_wd"] = 0.0
    out.append(dict(optimizer="muon", tag="iwd0", **cfg))

    cfg = dict(BASELINES["muon"]); cfg["muon_inner_wd"] = 5e-4
    out.append(dict(optimizer="muon", tag="iwd5e-04", **cfg))

    cfg = dict(BASELINES["muon"]); cfg["muon_momentum"] = 0.99; cfg["muon_inner_wd"] = 0.0
    out.append(dict(optimizer="muon", tag="mom0.99_iwd0", **cfg))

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
    else:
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
    print(f"{len(js)} jobs in HP sweep ({EPOCHS} epochs, T_max={SCHEDULE_EPOCHS})")
    for job in js:
        run_one(job, args.dry_run)

    if not args.dry_run:
        print("\n>>> Generating HP sweep summary")
        subprocess.run(
            [sys.executable, "summarize_hp_sweep.py", "--results-dir", RESULTS_DIR],
            check=False,
        )


if __name__ == "__main__":
    main()
