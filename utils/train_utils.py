"""
utils/train_utils.py — Per-epoch training, evaluation, checkpointing, and early stopping.
"""
import os
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# One-epoch helpers
# ---------------------------------------------------------------------------

def train_one_epoch(model: nn.Module,
                    loader,
                    optimizer: torch.optim.Optimizer,
                    criterion: nn.Module,
                    device: torch.device,
                    ) -> tuple[float, float]:
    """Train for one epoch.

    Returns:
        (avg_loss, accuracy_percent)
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    avg_loss = running_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def evaluate(model: nn.Module,
             loader,
             criterion: nn.Module,
             device: torch.device,
             ) -> tuple[float, float]:
    """Evaluate model on a data loader.

    Returns:
        (avg_loss, accuracy_percent)
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    avg_loss = running_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def save_checkpoint(model: nn.Module, path: str) -> None:
    """Save model state dict to *path*."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"  [Checkpoint] Saved → {path}")


def load_checkpoint(model: nn.Module, path: str, device: torch.device) -> nn.Module:
    """Load a previously saved state dict into *model*."""
    model.load_state_dict(torch.load(path, map_location=device))
    return model


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------

class EarlyStopping:
    """Stop training when validation loss stops improving.

    Args:
        patience: Number of epochs with no improvement before stopping.
        delta:    Minimum change to qualify as an improvement.
    """

    def __init__(self, patience: int = 7, delta: float = 0.0):
        self.patience = patience
        self.delta = delta
        self._counter = 0
        self._best_loss = float("inf")
        self.should_stop = False

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self._best_loss - self.delta:
            self._best_loss = val_loss
            self._counter = 0
        else:
            self._counter += 1
            if self._counter >= self.patience:
                self.should_stop = True
        return self.should_stop

    def reset(self) -> None:
        self._counter = 0
        self._best_loss = float("inf")
        self.should_stop = False
