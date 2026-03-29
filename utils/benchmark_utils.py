"""
utils/benchmark_utils.py — Model complexity and latency measurement.

Optional dependency: `thop` (pip install thop) for FLOPs counting.
If thop is not installed, get_flops() returns None gracefully.
"""
import time
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Parameter count
# ---------------------------------------------------------------------------

def count_parameters(model: nn.Module) -> float:
    """Return number of trainable parameters in millions."""
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return round(total / 1e6, 3)


# ---------------------------------------------------------------------------
# Latency measurement
# ---------------------------------------------------------------------------

def measure_latency(model: nn.Module,
                    device: torch.device,
                    input_size: tuple = (1, 3, 224, 224),
                    runs: int = 50,
                    warmup: int = 10,
                    ) -> float:
    """Measure average inference latency in milliseconds.

    Args:
        model:      Trained PyTorch model (already on *device*).
        device:     torch.device to run inference on.
        input_size: Shape of a single input batch.
        runs:       Number of timed forward passes.
        warmup:     Number of un-timed warm-up passes.

    Returns:
        Average latency in milliseconds.
    """
    model.eval()
    dummy = torch.randn(*input_size, device=device)

    # --- Warm-up ---
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)

    # --- Timed runs ---
    if device.type == "cuda":
        torch.cuda.synchronize()

    times = []
    with torch.no_grad():
        for _ in range(runs):
            start = time.perf_counter()
            _ = model(dummy)
            if device.type == "cuda":
                torch.cuda.synchronize()
            end = time.perf_counter()
            times.append((end - start) * 1000)  # convert to ms

    avg_ms = round(sum(times) / len(times), 3)
    return avg_ms


# ---------------------------------------------------------------------------
# FLOPs (optional — requires thop)
# ---------------------------------------------------------------------------

def get_flops(model: nn.Module,
              device: torch.device,
              input_size: tuple = (1, 3, 224, 224),
              ) -> float | None:
    """Return GFLOPs using `thop`, or None if thop is not installed.

    Args:
        model:      PyTorch model.
        device:     torch.device.
        input_size: Shape of a single dummy input.

    Returns:
        GFLOPs (float) or None.
    """
    try:
        from thop import profile, clever_format
    except ImportError:
        print("  [Benchmark] `thop` not installed — skipping FLOPs. "
              "Run: pip install thop")
        return None

    dummy = torch.randn(*input_size, device=device)
    model.eval()
    with torch.no_grad():
        flops, _ = profile(model, inputs=(dummy,), verbose=False)
    gflops = round(flops / 1e9, 3)
    return gflops
