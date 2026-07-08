"""Self-subtract mechanism from ISTVT Eq. (3)."""

from __future__ import annotations

import torch
from torch import nn


class SelfSubtract(nn.Module):
    """Replace later temporal slices by adjacent temporal differences.

    For an input ``I`` with shape ``(B, T + 1, HW + 1, C)``, ISTVT defines:

    ``I' = cat((I[:, 0:2], I[:, 2:] - I[:, 1:-1]), dim=1)``.

    The temporal classification row and first frame row are preserved. The
    result is used only to generate Query and Key in temporal attention; Value
    remains projected from the original input.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError("SelfSubtract expects (batch, time, spatial, channels).")
        if x.shape[1] < 2:
            return x
        return torch.cat((x[:, 0:2], x[:, 2:] - x[:, 1:-1]), dim=1)
