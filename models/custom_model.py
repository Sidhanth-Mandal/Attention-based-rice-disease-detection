
import math
import time
import torch
import torch.nn as nn


# ============================================================
# 1.  Full Model — MobileNetV2 with Spatial Attention
# ============================================================

import torchvision.models as models


class SpatialAttention(nn.Module):
    """Lightweight Spatial Attention Module (stable version).

    Design:
        Input (B, C, H, W)
            │
            ├─ AvgPool (channel-wise) → (B,1,H,W)
            ├─ MaxPool (channel-wise) → (B,1,H,W)
            │
            ├─ Concatenate → (B,2,H,W)
            │
            ├─ Conv 7×7 → (B,1,H,W)
            │
            ├─ Sigmoid
            │
            └─ Multiply with input
    """

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2

        self.conv = nn.Conv2d(
            2, 1, kernel_size=kernel_size,
            padding=padding, bias=False
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        x_cat = torch.cat([avg_out, max_out], dim=1)
        attention = self.sigmoid(self.conv(x_cat))

        return x * attention


class MobileNetV2_SpatialAttention(nn.Module):
    """MobileNetV2 backbone enhanced with Spatial Attention.

    Key Idea:
        Apply spatial attention ONLY at high-level features
        to highlight disease regions.

    Args:
        num_classes : number of output classes
        dropout     : dropout before classifier
    """

    def __init__(self,
                 num_classes: int = 6,
                 dropout: float = 0.2):
        super().__init__()

        # ----------------------------------------------------------
        # Backbone (NO pretrained weights)
        # ----------------------------------------------------------
        base_model = models.mobilenet_v2(weights=None)

        self.features = base_model.features      # (B, 1280, 7, 7)

        # ----------------------------------------------------------
        # Spatial Attention (applied once — stable)
        # ----------------------------------------------------------
        self.attention = SpatialAttention(kernel_size=7)

        # ----------------------------------------------------------
        # Head
        # ----------------------------------------------------------
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(base_model.last_channel, num_classes),
        )

        # Weight init (important since no pretrained)
        self._init_weights()

    # ----------------------------------------------------------
    # Forward
    # ----------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)        # (B, 1280, 7, 7)

        x = self.attention(x)       # spatial refinement

        x = self.head(x)

        return x

    # ----------------------------------------------------------
    # Weight Initialisation
    # ----------------------------------------------------------

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                       nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)


# ============================================================
# 2.  Utility helpers
# ============================================================

def count_parameters(model: nn.Module) -> tuple[int, float]:
    """Return (total_params_int, params_in_millions_float)."""
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, round(total / 1e6, 4)


def measure_latency(model: nn.Module,
                    device: torch.device,
                    input_size: tuple = (1, 3, 224, 224),
                    runs: int = 50,
                    warmup: int = 10) -> float:
    """Average inference latency in ms (CPU)."""
    model.eval()
    dummy = torch.randn(*input_size, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)
    times = []
    with torch.no_grad():
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model(dummy)
            times.append((time.perf_counter() - t0) * 1000)
    return round(sum(times) / len(times), 2)


def get_flops(model: nn.Module,
              device: torch.device,
              input_size: tuple = (1, 3, 224, 224)) -> float | None:
    """GFLOPs via thop; returns None if thop not installed."""
    try:
        from thop import profile
    except ImportError:
        return None
    dummy = torch.randn(*input_size, device=device)
    model.eval()
    with torch.no_grad():
        flops, _ = profile(model, inputs=(dummy,), verbose=False)
    return round(flops / 1e9, 3)




