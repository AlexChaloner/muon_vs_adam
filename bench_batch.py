"""Benchmark training throughput vs batch size on this GPU.

Time-budgeted: each batch size gets a fixed warmup duration and a fixed
measurement duration, so small batches get many more iterations than
large ones. Reports samples/sec.

Usage:
    uv run python bench_batch.py
"""

import time
from itertools import cycle

import torch
import torch.nn as nn

from data import get_cifar10_loaders
from models import resnet18_cifar


def benchmark(batch_size: int, warmup_s: float = 5.0, measure_s: float = 10.0) -> dict:
    dev = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    try:
        loader, _ = get_cifar10_loaders(batch_size=batch_size, num_workers=4)
        model = resnet18_cifar().to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()

        it = cycle(loader)

        def step():
            x, y = next(it)
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
            return x.size(0)

        # Warmup
        torch.cuda.synchronize()
        t_end = time.perf_counter() + warmup_s
        warmup_steps = 0
        while time.perf_counter() < t_end:
            step()
            warmup_steps += 1
        torch.cuda.synchronize()

        # Measure
        n_samples = 0
        n_steps = 0
        t0 = time.perf_counter()
        t_end = t0 + measure_s
        while time.perf_counter() < t_end:
            n_samples += step()
            n_steps += 1
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        mem = torch.cuda.max_memory_allocated() / 1024**3
        return dict(
            batch=batch_size,
            samples_per_s=n_samples / elapsed,
            ms_per_step=1000 * elapsed / n_steps,
            peak_gb=mem,
            warmup_steps=warmup_steps,
            measure_steps=n_steps,
            ok=True,
        )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return dict(batch=batch_size, ok=False, error="OOM")
    except Exception as e:
        torch.cuda.empty_cache()
        return dict(batch=batch_size, ok=False, error=str(e)[:80])


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print(f"Protocol: 5s warmup, 10s measure per batch size\n")

    batch_sizes = [16, 32, 64, 128, 256, 512, 1024]
    results = []
    for bs in batch_sizes:
        r = benchmark(bs)
        results.append(r)
        if r["ok"]:
            print(f"batch={bs:>5}  {r['samples_per_s']:>9.0f} samples/s  "
                  f"{r['ms_per_step']:>7.2f} ms/step  peak {r['peak_gb']:.2f} GB  "
                  f"(warmup={r['warmup_steps']}, measure={r['measure_steps']})")
        else:
            print(f"batch={bs:>5}  FAILED: {r['error']}")

    print("\nSpeedup vs batch=128:")
    base = next((r for r in results if r.get("ok") and r["batch"] == 128), None)
    if base:
        for r in results:
            if r.get("ok"):
                speedup = r["samples_per_s"] / base["samples_per_s"]
                print(f"  batch={r['batch']:>5}  {speedup:.2f}x")


if __name__ == "__main__":
    main()
