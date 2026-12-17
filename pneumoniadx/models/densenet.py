"""DenseNet121 visual backbone for Pneumonia detection (proposal Section 3)."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class PneumoniaDenseNet(nn.Module):
    """DenseNet121 feature extractor + 1-logit Pneumonia head.

    * ``forward_features`` returns the last conv map (B,1024,7,7) after ReLU. It is
      used by Grad-CAM and (flattened to 49 tokens) by the cross-attention fusion.
    * ``head`` = global-average-pool -> dropout -> linear.
    """

    feat_dim = 1024

    def __init__(self, pretrained: bool = True, dropout: float = 0.2):
        super().__init__()
        from torchvision.models import DenseNet121_Weights, densenet121
        base = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features = base.features
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(self.feat_dim, 1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.features(x))  # not in-place: Grad-CAM needs the tensor

    def head(self, fmap: torch.Tensor) -> torch.Tensor:
        pooled = fmap.mean(dim=(2, 3))
        return self.fc(self.dropout(pooled))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns Pneumonia logits, shape (B,)."""
        return self.head(self.forward_features(x)).squeeze(1)

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Spatial tokens for fusion, shape (B,49,1024) for 224x224 input."""
        return self.forward_features(x).flatten(2).transpose(1, 2)

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.features.parameters():
            p.requires_grad = trainable


def save_vision_checkpoint(model: PneumoniaDenseNet, path: Path, meta: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_vision_checkpoint(path: Path, device: str | torch.device = "cpu"):
    """Returns (model in eval mode, meta dict). ``meta['threshold']`` is the
    validation-selected decision threshold."""
    ckpt = torch.load(path, map_location=device)
    model = PneumoniaDenseNet(pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt.get("meta", {})
