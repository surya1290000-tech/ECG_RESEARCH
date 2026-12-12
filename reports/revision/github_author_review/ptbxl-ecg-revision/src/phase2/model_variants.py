"""
Unified Phase 2 Model Registry, Pooling Ablations, Cross-Backbone Attention,
Multi-Label Losses, and Controlled Paired Initialization / Batch Ordering.
"""

import copy
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.ecg_resnet import ECGResNet, NUM_CLASSES, CLASS_NAMES
from src.models.attention_pooling import ECGResNetAttention, TemporalAttentionPooling
from src.models.xresnet1d import XResNet1D, build_xresnet1d
from src.models.inceptiontime1d import InceptionTime1D, build_inceptiontime1d


class GeMPool1d(nn.Module):
    """Learnable Generalized Mean Pooling over the temporal axis."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Preserve sign stability under ReLU / non-negative post-activation feature maps
        p_clamped = self.p.clamp(min=1.0, max=10.0)
        return x.clamp(min=self.eps).pow(p_clamped).mean(dim=-1).pow(1.0 / p_clamped)


class SETemporalPool1d(nn.Module):
    """Lightweight Squeeze-and-Excitation channel reweighting followed by GAP."""

    def __init__(self, channels: int = 512, reduction: int = 16):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gap = x.mean(dim=-1)
        scale = self.fc(gap)
        return gap * scale


def _extract_ecgresnet_backbone_and_head(model: ECGResNet) -> Tuple[nn.Module, nn.Module]:
    return model, model.classifier


def _forward_ecgresnet_features(backbone: ECGResNet, x: torch.Tensor) -> torch.Tensor:
    x = backbone.stem(x)
    x = backbone.block1(x)
    x = backbone.block2(x)
    x = backbone.block3(x)
    x = backbone.block4(x)
    return x


class ECGResNetPoolingAblation(nn.Module):
    """
    ECGResNet backbone with configurable temporal pooling mechanism for R1-08 / R3-M05 ablations:
      - 'gmp': Global Max Pooling
      - 'gap_gmp': Concatenated GAP + GMP followed by Linear(1024, 512) projection into classifier
      - 'gem': Learnable Generalized Mean Pooling (+1 param)
      - 'se_gap': Squeeze-and-Excitation reweighted GAP
    """

    def __init__(self, pooling_type: str, num_classes: int = NUM_CLASSES):
        super().__init__()
        base = ECGResNet(num_classes=num_classes)
        self.stem = base.stem
        self.block1 = base.block1
        self.block2 = base.block2
        self.block3 = base.block3
        self.block4 = base.block4
        self.classifier = base.classifier
        self.pooling_type = pooling_type

        if pooling_type == "gmp":
            self.pool = nn.AdaptiveMaxPool1d(1)
            self.proj = None
        elif pooling_type == "gap_gmp":
            self.avg_pool = nn.AdaptiveAvgPool1d(1)
            self.max_pool = nn.AdaptiveMaxPool1d(1)
            self.proj = nn.Linear(1024, 512, bias=True)
        elif pooling_type == "gem":
            self.pool = GeMPool1d(p=3.0)
            self.proj = None
        elif pooling_type == "se_gap":
            self.pool = SETemporalPool1d(channels=512, reduction=16)
            self.proj = None
        else:
            raise ValueError(f"Unsupported pooling_type: {pooling_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        if self.pooling_type == "gmp":
            feat = self.pool(x).squeeze(-1)
        elif self.pooling_type == "gap_gmp":
            a = self.avg_pool(x).squeeze(-1)
            m = self.max_pool(x).squeeze(-1)
            feat = self.proj(torch.cat([a, m], dim=-1))
        else:
            feat = self.pool(x)

        return self.classifier(feat)


class XResNet1DAttention(nn.Module):
    """XResNet1D backbone with lightweight TemporalAttentionPooling (+513 params, R3-M06)."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        base = build_xresnet1d(num_classes=num_classes)
        self.stem = base.stem
        self.block1 = base.block1
        self.block2 = base.block2
        self.block3 = base.block3
        self.block4 = base.block4
        self.pool = TemporalAttentionPooling(in_channels=512)
        self.classifier = base.classifier

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        if return_attn:
            pooled, weights = self.pool(x, return_attn_weights=True)
            return self.classifier(pooled), weights
        return self.classifier(self.pool(x))


class InceptionTime1DAttention(nn.Module):
    """InceptionTime1D backbone with lightweight TemporalAttentionPooling (+513 params, R3-M06)."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        base = build_inceptiontime1d(num_classes=num_classes)
        self.blocks = base.blocks
        self.pool = TemporalAttentionPooling(in_channels=512)
        self.classifier = base.classifier

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        x = self.blocks(x)
        if return_attn:
            pooled, weights = self.pool(x, return_attn_weights=True)
            return self.classifier(pooled), weights
        return self.classifier(self.pool(x))


MODEL_REGISTRY = {
    "ecg_resnet_gap": lambda n=NUM_CLASSES: ECGResNet(num_classes=n),
    "ecg_resnet_attention": lambda n=NUM_CLASSES: ECGResNetAttention(num_classes=n),
    "xresnet1d": lambda n=NUM_CLASSES: build_xresnet1d(num_classes=n),
    "inceptiontime1d": lambda n=NUM_CLASSES: build_inceptiontime1d(num_classes=n),
    "ecg_resnet_gmp": lambda n=NUM_CLASSES: ECGResNetPoolingAblation("gmp", num_classes=n),
    "ecg_resnet_gap_gmp": lambda n=NUM_CLASSES: ECGResNetPoolingAblation("gap_gmp", num_classes=n),
    "ecg_resnet_gem": lambda n=NUM_CLASSES: ECGResNetPoolingAblation("gem", num_classes=n),
    "ecg_resnet_se_gap": lambda n=NUM_CLASSES: ECGResNetPoolingAblation("se_gap", num_classes=n),
    "xresnet1d_attention": lambda n=NUM_CLASSES: XResNet1DAttention(num_classes=n),
    "inceptiontime1d_attention": lambda n=NUM_CLASSES: InceptionTime1DAttention(num_classes=n),
}


def build_model(model_key: str, num_classes: int = NUM_CLASSES) -> nn.Module:
    """Instantiate any supported baseline or Phase 2 ablation architecture."""
    if model_key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model_key '{model_key}'. Valid: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[model_key](num_classes)


def build_paired_backbone_pair(seed: int, num_classes: int = NUM_CLASSES) -> Tuple[ECGResNet, ECGResNetAttention]:
    """
    Create ECGResNet-GAP and ECGResNet-Attention sharing BIT-IDENTICAL initial weights
    across `stem`, `block1..block4`, and `classifier` (`R2-02` RNG-stream fix).
    The 513-param attention pooling layer uses an isolated seed offset (`seed + 10000`).
    """
    torch.manual_seed(seed)
    gap_model = ECGResNet(num_classes=num_classes)

    torch.manual_seed(seed + 10000)
    attn_model = ECGResNetAttention(num_classes=num_classes)

    # Copy exact shared backbone & classifier parameters + buffers
    for module_name in ("stem", "block1", "block2", "block3", "block4", "classifier"):
        src_mod = getattr(gap_model, module_name)
        dst_mod = getattr(attn_model, module_name)
        dst_mod.load_state_dict(copy.deepcopy(src_mod.state_dict()), strict=True)

    return gap_model, attn_model


def generate_epoch_permutations(n_samples: int, n_epochs: int, seed: int) -> np.ndarray:
    """
    Generate shared deterministic training sample permutations `(n_epochs, n_samples)` so paired
    models observe identical mini-batch compositions in every epoch (`R2-02`).
    """
    rng = np.random.default_rng(seed)
    perms = np.empty((n_epochs, n_samples), dtype=np.int64)
    for ep in range(n_epochs):
        perms[ep] = rng.permutation(n_samples)
    return perms


class MultiLabelFocalLoss(nn.Module):
    """Multi-label binary focal loss operating on logits (`R3-M09`)."""

    def __init__(self, gamma: float = 2.0, pos_weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.gamma = gamma
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight)
        else:
            self.pos_weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none", pos_weight=self.pos_weight
        )
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        focal_factor = (1.0 - pt).pow(self.gamma)
        return (focal_factor * bce).mean()


def create_multilabel_loss(
    loss_mode: str = "bce",
    train_targets: Optional[np.ndarray] = None,
    device: Optional[torch.device] = None,
    focal_gamma: float = 2.0,
) -> nn.Module:
    """Factory for standard BCE, pos_weight-balanced BCE, or multi-label focal loss."""
    if loss_mode == "bce":
        return nn.BCEWithLogitsLoss()

    pos_weight_tensor = None
    if train_targets is not None:
        pos_counts = np.clip(train_targets.sum(axis=0), 1.0, None)
        neg_counts = np.clip(len(train_targets) - pos_counts, 1.0, None)
        weights = (neg_counts / pos_counts).astype(np.float32)
        pos_weight_tensor = torch.tensor(weights, dtype=torch.float32)
        if device is not None:
            pos_weight_tensor = pos_weight_tensor.to(device)

    if loss_mode == "weighted_bce":
        if pos_weight_tensor is None:
            raise ValueError("train_targets required to compute pos_weight for weighted_bce")
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    if loss_mode == "focal_bce":
        return MultiLabelFocalLoss(gamma=focal_gamma, pos_weight=None).to(device or "cpu")
    if loss_mode == "weighted_focal_bce":
        if pos_weight_tensor is None:
            raise ValueError("train_targets required for weighted_focal_bce")
        return MultiLabelFocalLoss(gamma=focal_gamma, pos_weight=pos_weight_tensor).to(device or "cpu")
    raise ValueError(f"Unknown loss_mode: {loss_mode}")
