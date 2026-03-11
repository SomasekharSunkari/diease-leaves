# src/model.py
# MobileNetV3-Large + CBAM Attention for plant disease classification
# Lightweight hybrid model optimized for CPU inference

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights


# ─────────────────────────────────────────────────────────────────────────────
#  CBAM — Convolutional Block Attention Module
#  Adds spatial + channel attention (lightweight transformer-like attention)
#  Paper: "CBAM: Convolutional Block Attention Module" (Woo et al., 2018)
# ─────────────────────────────────────────────────────────────────────────────

class ChannelAttention(nn.Module):
    """Squeeze-and-excitation style channel attention."""
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(in_channels // reduction, 8)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, in_channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    """Spatial attention using avg+max pooling across channels."""
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size,
                              padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        combined = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(combined))


class CBAM(nn.Module):
    """Full CBAM: Channel Attention → Spatial Attention."""
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        self.channel_att = ChannelAttention(in_channels, reduction)
        self.spatial_att = SpatialAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.channel_att(x)   # scale channels
        x = x * self.spatial_att(x)   # scale spatial positions
        return x


# ─────────────────────────────────────────────────────────────────────────────
#  Main Model: MobileNetV3-Large + CBAM + Custom Classifier
# ─────────────────────────────────────────────────────────────────────────────

class PlantDiseaseModel(nn.Module):
    """
    Hybrid CNN + Attention model for plant disease classification.

    Architecture:
        MobileNetV3-Large backbone (pretrained ImageNet)
          → CBAM attention on last feature map (960 channels)
          → Global Average Pooling
          → Dropout + Linear classifier

    Why MobileNetV3 + CBAM?
        - MobileNetV3 is optimized for CPU with depthwise-separable convolutions
        - CBAM provides attention (like ViT's self-attention) at ~1% of ViT's cost
        - Total ~5.4M params, runs in ~200ms on CPU
    """

    def __init__(self, num_classes: int, pretrained: bool = True):
        super().__init__()

        # Load pretrained MobileNetV3-Large backbone
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        base = mobilenet_v3_large(weights=weights)

        # Feature extractor (outputs 960-channel feature maps)
        self.features = base.features   # shape: (B, 960, H, W)

        # CBAM attention module on 960-channel features
        self.cbam = CBAM(in_channels=960, reduction=16)

        # Global pooling + classification head
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(960, 512),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)       # (B, 960, H, W)
        x = self.cbam(x)           # attention refinement
        x = self.pool(x)           # (B, 960, 1, 1)
        x = self.classifier(x)     # (B, num_classes)
        return x


# ─────────────────────────────────────────────────────────────────────────────
#  Factory & Export Utilities
# ─────────────────────────────────────────────────────────────────────────────

def get_model(num_classes: int, pretrained: bool = True) -> PlantDiseaseModel:
    """Create and return the plant disease model."""
    model = PlantDiseaseModel(num_classes=num_classes, pretrained=pretrained)
    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model: MobileNetV3-Large + CBAM")
    print(f"  Total params  : {total_params:,}")
    print(f"  Trainable     : {trainable:,}")
    print(f"  Output classes: {num_classes}")
    return model


def export_to_onnx(
    model: PlantDiseaseModel,
    save_path: str,
    img_size: int = 160,
) -> None:
    """Export model to ONNX format for fast CPU inference (~3-5x speedup)."""
    model.eval()
    dummy = torch.randn(1, 3, img_size, img_size)

    torch.onnx.export(
        model,
        dummy,
        save_path,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,       # Force legacy exporter — new dynamo exporter doesn't support AdaptiveMaxPool2d yet
    )
    print(f"  ONNX model exported to: {save_path}")


def load_checkpoint(checkpoint_path: str, num_classes: int) -> PlantDiseaseModel:
    """Load a trained model from a .pth checkpoint."""
    model = get_model(num_classes=num_classes, pretrained=False)
    state = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    print(f"  Loaded checkpoint: {checkpoint_path}")
    print(f"  Best val accuracy: {state.get('best_val_acc', 'N/A')}")
    return model
