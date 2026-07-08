"""Prediction head for ISTVT."""

from __future__ import annotations

import torch
from torch import nn


class BinaryPredictionHead(nn.Module):
    """LayerNorm plus a single fake logit for BCEWithLogitsLoss."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))

    def forward(self, cls_token: torch.Tensor) -> torch.Tensor:
        return self.net(cls_token)
