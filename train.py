"""
train.py — Main benchmarking & training entry point.

Usage:
    # Train all models defined in config.MODEL_NAMES
    python train.py

    # Override from command line
    python train.py --epochs 5 --batch-size 16 --models mobilenet_v2 custom

Results are written to:
    results/benchmark_results.csv
    results/benchmark_results.json
    results/checkpoints/<model_name>_best.pt
"""
import argparse
import csv
import json
import os
import sys
import time

import torch
import torch.nn as nn

import config
from models import get_model
from utils.data_utils import get_dataloaders
from utils.train_utils import (
    train_one_epoch,
    evaluate,
    save_checkpoint,
    EarlyStopping,
)
from utils.benchmark_utils import count_parameters, measure_latency, get_flops


# ---------------------------------------------------------------------------
# Argument parsing  (all args fall back to config.py defaults)
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rice Leaf Disease — Model Benchmarking Pipeline"
    )
    parser.add_argument(
        "--epochs", type=int, default=config.NUM_EPOCHS,
        help="Number of training epochs (default: %(default)s)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=config.BATCH_SIZE,
        help="Mini-batch size (default: %(default)s)",
    )
    parser.add_argument(
        "--lr", type=float, default=config.LEARNING_RATE,
        help="Initial learning rate (default: %(default)s)",
    )
    parser.add_argument(
        "--models", nargs="+", default=config.MODEL_NAMES,
        help="Models to benchmark (space-separated). "
             f"Available: {config.MODEL_NAMES}",
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Force device: 'cpu' or 'cuda'. Auto-detected if omitted.",
    )
    parser.add_argument(
        "--results-dir", type=str, default=config.RESULTS_DIR,
        help="Directory to save results (default: %(default)s)",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------

def get_device(forced: str | None = None) -> torch.device:
    if forced:
        device = torch.device(forced)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    return device


# ---------------------------------------------------------------------------
# Single-model training run
# ---------------------------------------------------------------------------

def train_model(
    model_name: str,
    num_classes: int,
    train_loader,
    val_loader,
    device: torch.device,
    args: argparse.Namespace,
) -> dict:
    """Train one model and return its benchmark metrics.

    Returns:
        dict with keys: model, params_M, flops_G, latency_ms,
                        best_val_acc, best_val_loss, total_train_time_s
    """
    print("\n" + "=" * 65)
    print(f"  Model : {model_name}")
    print("=" * 65)

    # --- Instantiate ---
    try:
        model = get_model(model_name, num_classes)
    except ImportError as e:
        print(f"  [SKIP] {e}")
        return {}
    model = model.to(device)

    # --- Loss / Optimiser / Scheduler ---
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=config.LR_STEP_SIZE,
        gamma=config.LR_GAMMA,
    )
    early_stopping = EarlyStopping(patience=config.EARLY_STOP_PATIENCE)

    # --- Checkpoint path ---
    checkpoint_path = os.path.join(
        args.results_dir, "checkpoints", f"{model_name}_best.pt"
    )

    # --- Training loop ---
    best_val_loss = float("inf")
    best_val_acc  = 0.0
    wall_start    = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        print(
            f"  Epoch [{epoch:>3}/{args.epochs}] "
            f"Train: loss={train_loss:.4f} acc={train_acc:.2f}%  |  "
            f"Val: loss={val_loss:.4f} acc={val_acc:.2f}%"
        )

        # Save best checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc  = val_acc
            save_checkpoint(model, checkpoint_path)

        # Early stopping
        if early_stopping(val_loss):
            print(f"  [EarlyStopping] No improvement for "
                  f"{config.EARLY_STOP_PATIENCE} epochs — stopping.")
            break

    total_time = round(time.time() - wall_start, 1)
    print(f"  Training finished in {total_time}s  |  "
          f"Best val acc: {best_val_acc:.2f}%  loss: {best_val_loss:.4f}")

    # --- Benchmark metrics (on CPU for fair comparison) ---
    bench_device = torch.device("cpu")
    model.to(bench_device)

    params_m  = count_parameters(model)
    latency   = measure_latency(model, bench_device, runs=config.LATENCY_RUNS)
    flops_g   = get_flops(model, bench_device)

    print(f"  Params : {params_m}M")
    print(f"  FLOPs  : {flops_g}G" if flops_g is not None else "  FLOPs  : N/A (install thop)")
    print(f"  Latency: {latency}ms (CPU, batch=1)")

    return {
        "model":             model_name,
        "params_M":          params_m,
        "flops_G":           flops_g,
        "latency_ms":        latency,
        "best_val_acc":      round(best_val_acc, 4),
        "best_val_loss":     round(best_val_loss, 6),
        "total_train_time_s": total_time,
    }


# ---------------------------------------------------------------------------
# Results persistence
# ---------------------------------------------------------------------------

def save_results(results: list[dict], results_dir: str) -> None:
    os.makedirs(results_dir, exist_ok=True)

    csv_path  = os.path.join(results_dir, "benchmark_results.csv")
    json_path = os.path.join(results_dir, "benchmark_results.json")

    # Filter out empty rows (skipped models)
    valid = [r for r in results if r]

    # CSV
    if valid:
        fieldnames = list(valid[0].keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(valid)
        print(f"\n[Results] CSV  → {csv_path}")

    # JSON (pretty-printed)
    with open(json_path, "w") as f:
        json.dump(valid, f, indent=4)
    print(f"[Results] JSON → {json_path}")


# ---------------------------------------------------------------------------
# Pretty summary table
# ---------------------------------------------------------------------------

def print_summary_table(results: list[dict]) -> None:
    valid = [r for r in results if r]
    if not valid:
        print("\n[Summary] No results to display.")
        return

    header = (
        f"{'Model':<22} {'Params(M)':>10} {'FLOPs(G)':>10} "
        f"{'Latency(ms)':>12} {'Val Acc(%)':>11} {'Val Loss':>10}"
    )
    sep = "-" * len(header)
    print(f"\n{sep}\n{header}\n{sep}")
    for r in valid:
        flops = f"{r['flops_G']:.3f}" if r["flops_G"] is not None else "N/A"
        print(
            f"{r['model']:<22} {r['params_M']:>10.3f} {flops:>10} "
            f"{r['latency_ms']:>12.1f} {r['best_val_acc']:>11.2f} "
            f"{r['best_val_loss']:>10.6f}"
        )
    print(sep)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    # Override batch size in config so data_utils picks it up
    config.BATCH_SIZE = args.batch_size

    device = get_device(args.device)

    print("\n[Dataset] Loading…")
    train_loader, val_loader, class_names = get_dataloaders(config)
    num_classes = len(class_names)

    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(os.path.join(args.results_dir, "checkpoints"), exist_ok=True)

    results = []
    for model_name in args.models:
        result = train_model(
            model_name  = model_name,
            num_classes = num_classes,
            train_loader= train_loader,
            val_loader  = val_loader,
            device      = device,
            args        = args,
        )
        results.append(result)

    save_results(results, args.results_dir)
    print_summary_table(results)
    print("\n[Done] Benchmarking complete.")


if __name__ == "__main__":
    main()
