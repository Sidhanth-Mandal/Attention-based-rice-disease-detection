"""
models/model_factory.py — Unified model factory.

Usage:
    from models import get_model
    model = get_model("mobilenet_v2", num_classes=6)

Supported model names:
    mobilenet_v2        — torchvision, ImageNet pretrained
    shufflenet_v2_x1_0  — torchvision, ImageNet pretrained
    efficientnet_b0     — torchvision, ImageNet pretrained
    ghostnet            — timm (pip install timm), ImageNet pretrained
    custom              — MobileNetV1_SpatialAttention (SLAM, no pretrained weights)
"""
import torch.nn as nn
from torchvision import models

from .custom_model import MobileNetV2_SpatialAttention


# ---------------------------------------------------------------------------
# Internal helpers — one function per model family
# ---------------------------------------------------------------------------

def _mobilenet_v2(num_classes: int) -> nn.Module:
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def _shufflenet_v2_x1_0(num_classes: int) -> nn.Module:
    weights = models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1
    model = models.shufflenet_v2_x1_0(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def _efficientnet_b0(num_classes: int) -> nn.Module:
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def _ghostnet(num_classes: int) -> nn.Module:
    """GhostNet via timm. Raises ImportError if timm is not installed."""
    try:
        import timm  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "[GhostNet] `timm` is required. Install with: pip install timm"
        ) from exc

    import timm
    model = timm.create_model("ghostnet_100", pretrained=True, num_classes=num_classes)
    return model


def _custom(num_classes: int) -> nn.Module:
    """MobileNetV1 + Spatial Lesion Attention Module (SLAM)."""
    return MobileNetV2_SpatialAttention(num_classes=num_classes)


# ---------------------------------------------------------------------------
# Registry & public API
# ---------------------------------------------------------------------------

_REGISTRY: dict[str, callable] = {
    "mobilenet_v2":       _mobilenet_v2,
    "shufflenet_v2_x1_0": _shufflenet_v2_x1_0,
    "efficientnet_b0":    _efficientnet_b0,
    "ghostnet":           _ghostnet,
    "custom":             _custom,
}


def get_model(model_name: str, num_classes: int) -> nn.Module:
    """Instantiate a model by name with the correct output head.

    Args:
        model_name:  One of the keys in _REGISTRY.
        num_classes: Number of target classes.

    Returns:
        nn.Module ready for training (weights NOT moved to device).

    Raises:
        ValueError: If *model_name* is not in the registry.
        ImportError: If a model's optional dependency is missing.
    """
    if model_name not in _REGISTRY:
        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Available: {list(_REGISTRY.keys())}"
        )
    model = _REGISTRY[model_name](num_classes)
    return model
