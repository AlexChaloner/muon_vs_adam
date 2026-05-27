# Muon vs Adam vs AdamW on CIFAR-10

A small, reproducible comparison of the [Muon](https://github.com/KellerJordan/Muon)
optimizer against Adam and AdamW, training a CIFAR-variant ResNet-18 on CIFAR-10.

Muon (Jordan et al.) applies Newton–Schulz orthogonalization to the momentum
buffer of 2D weight matrices and routinely tolerates learning rates 10–50× higher
than Adam. This repo asks the obvious follow-up: on a small, classic vision
benchmark, does that translate into better final accuracy, faster wall-clock
convergence, or just LR robustness?

## Headline results (100 epochs, batch 128, cosine LR)

| Optimizer | Best LR | Val acc | ms/step | Wall time |
|-----------|---------|---------|---------|-----------|
| Adam      | 3e-4    | 0.9250  | 16.8    | 655 s     |
| AdamW     | 3e-4    | 0.9359  | 21.7    | 847 s     |
| **Muon**  | 1e-2    | **0.9478** | 40.4 | 1581 s   |

Muon wins on final accuracy (+1.2 pp over AdamW, +2.3 pp over Adam) but pays
roughly 2× per step for the Newton–Schulz iteration. It is also dramatically
more LR-robust: Adam collapses to 73% val acc at LR=3e-3 while Muon barely
moves across its whole grid.

Full table: [`results/summary.txt`](results/summary.txt).

## Plots

### Val accuracy at each optimizer's best LR

![Val accuracy vs epoch (best LR)](results/plots/val_acc_vs_epoch_bestlr.png)

### Same comparison, but on wall-clock time

Muon's per-step cost matters here — Adam reaches its plateau sooner in seconds,
even though Muon ends higher.

![Val accuracy vs wall-clock seconds (best LR)](results/plots/val_acc_vs_elapsed_s_bestlr.png)

### LR sensitivity across the full grid

![Val accuracy vs epoch, all LRs](results/plots/val_acc_vs_epoch_alllrs.png)

### Train loss at best LR

![Train loss vs epoch (best LR)](results/plots/train_loss_vs_epoch_bestlr.png)

Additional plots (loss vs step, loss vs wall-clock, etc.) live in
[`results/plots/`](results/plots).

## Hyperparameter sweeps

Beyond the main LR grid, [`hp_sweep_full.py`](hp_sweep_full.py) sweeps a few
secondary HPs at 100 epochs (β₁, β₂, weight decay for Adam/AdamW; momentum and
inner-AdamW weight decay for Muon). Summary table in
[`results/hp_sweep_full/summary.txt`](results/hp_sweep_full/summary.txt).

![Final val accuracy across HP sweep](results/hp_sweep_full/plots/final_val_acc.png)

Takeaways from the sweep:
- **Adam** improves substantially when weight decay is dropped to 0 or 1e-4
  (default 1e-2 was hurting it); reaches 93.75% at LR=3e-4, wd=0.
- **AdamW** is largely insensitive to (β₁, β₂, wd) at this scale.
- **Muon** is insensitive to momentum (0.9–0.99) and inner AdamW weight decay.

## Reproducing

Requires Python 3.12, CUDA 12.4-compatible GPU, and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                  # install deps (pulls torch from PyTorch's cu124 index)
uv run python run_experiment.py          # 9 main runs (3 optimizers × 3 LRs), ~3 hours on a single GPU
uv run python plot_results.py            # regenerate plots + summary
uv run python hp_sweep_full.py           # secondary HP sweep (slower)
uv run python plot_hp_sweep.py --sweep-dir results/hp_sweep_full
```

A single run takes 10–25 minutes depending on optimizer:

```bash
uv run python train.py --optimizer muon --lr 1e-2 --seed 0 --epochs 100
```

CIFAR-10 is downloaded from HuggingFace on first run into `./data/` (~130 MB,
gitignored).

## Code layout

- [`muon.py`](muon.py) — Muon optimizer, vendored from Keller Jordan's
  [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt).
- [`models.py`](models.py) — CIFAR variant ResNet-18 (3×3 first conv, no
  maxpool); `get_muon_param_groups()` routes conv/linear hidden weights to
  Muon and BN/biases/classifier head to its inner AdamW.
- [`data.py`](data.py) — CIFAR-10 dataloaders with standard augmentation.
- [`train.py`](train.py) — single-run training loop.
- [`run_experiment.py`](run_experiment.py) — main LR×seed sweep driver.
- [`hp_sweep.py`](hp_sweep.py) / [`hp_sweep_full.py`](hp_sweep_full.py) —
  secondary HP sweeps (15-epoch quick scan and 100-epoch full).
- [`plot_results.py`](plot_results.py),
  [`plot_hp_sweep.py`](plot_hp_sweep.py),
  [`plot_best_compare.py`](plot_best_compare.py),
  [`summarize_hp_sweep.py`](summarize_hp_sweep.py) — plotting / summary utilities.
- [`bench_batch.py`](bench_batch.py) — per-step timing benchmark.

## Param routing in Muon

Muon is designed for 2D weight matrices. For this ResNet:

- **Muon** params (~11.16 M): conv and linear hidden weights, treated as
  2D matrices (conv weights flattened to `[out, in·kH·kW]` inside Muon).
- **Inner AdamW** params (~14.7 K): BatchNorm scale/shift, biases, and the
  final classifier head.

The inner AdamW LR is held fixed at 3e-4; only the outer Muon LR is scheduled.

## Notes & caveats

- Single-seed numbers for AdamW and Muon — the main sweep used 3 seeds for
  Adam (the most LR-sensitive) but only 1 for the others to save compute.
  Treat ±0.1 pp differences as noise.
- Per-step times include the full forward/backward/optimizer step on a single
  RTX-class GPU; absolute numbers will shift with hardware.
- Muon's Newton–Schulz is run for 5 iterations (`ns_steps=5`), the default in
  Jordan's implementation.
