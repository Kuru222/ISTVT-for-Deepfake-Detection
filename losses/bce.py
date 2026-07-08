"""Binary classification loss used by ISTVT."""

from __future__ import annotations

from torch import nn


def build_bce_loss() -> nn.BCEWithLogitsLoss:
    return nn.BCEWithLogitsLoss()
