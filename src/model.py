"""ConvNeXt Multi-Head model predicting both crop type and per-crop disease/pest condition."""
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torchvision import models

sys.path.insert(0, str(Path(__file__).parent))
from labels import CROPS, parse_condition_category  # noqa: F401


class ConvNeXtMultiHeadClassifier(nn.Module):
    """Shared ConvNeXt backbone with a 3-class crop head and per-crop condition heads."""

    def __init__(
        self,
        crop_class_counts: Dict[str, int],
        arch: str = "tiny",
        pretrained: bool = True,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.arch = arch
        self.crops = tuple(CROPS)
        if arch == "tiny":
            weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = models.convnext_tiny(weights=weights)
        elif arch == "small":
            weights = models.ConvNeXt_Small_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = models.convnext_small(weights=weights)
        else:
            raise ValueError(f"Unsupported arch '{arch}'. Choose 'tiny' or 'small'.")

        self.features = backbone.features
        self.avgpool = backbone.avgpool
        # backbone.classifier[0] is LayerNorm2d(768), [1] is Flatten(1)
        self.norm_flatten = nn.Sequential(backbone.classifier[0], backbone.classifier[1])
        feat_dim = backbone.classifier[2].in_features

        self.crop_head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feat_dim, len(self.crops)),
        )
        self.condition_heads = nn.ModuleDict({
            crop: nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(feat_dim, crop_class_counts[crop]),
            )
            for crop in self.crops
        })

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        return self.norm_flatten(x)

    def forward_with_features(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        """Return crop logits, condition logits, and normalized backbone feature embeddings."""
        feat = self.extract_features(x)
        crop_logits = self.crop_head(feat)
        cond_logits = {crop: head(feat) for crop, head in self.condition_heads.items()}
        return crop_logits, cond_logits, feat

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        crop_logits, cond_logits, _ = self.forward_with_features(x)
        return crop_logits, cond_logits

    def forward_tuple(
        self, x: torch.Tensor, include_features: bool = False
    ) -> Tuple[torch.Tensor, ...]:
        """Fixed-order tuple output for clean ONNX tracing/export."""
        crop_logits, cond_logits, feat = self.forward_with_features(x)
        outs = (
            crop_logits,
            cond_logits["chili"],
            cond_logits["corn"],
            cond_logits["rice"],
        )
        return outs + (feat,) if include_features else outs
