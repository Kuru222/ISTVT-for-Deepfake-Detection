"""Temporal self-attention with ISTVT self-subtract."""

from __future__ import annotations

import torch
from torch import nn

from .self_subtract import SelfSubtract


class TemporalSelfAttention(nn.Module):
    """Temporal attention from Eq. (1), with self-subtract for Q and K."""

    def __init__(
        self,
        dim: int = 728,
        heads: int = 8,
        dropout: float = 0.0,
        store_attention: bool = True,
    ) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}.")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        self.store_attention = store_attention

        self.self_subtract = SelfSubtract()
        self.to_qk = nn.Linear(dim, dim * 2, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))
        self.last_attention: torch.Tensor | None = None

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, time, spatial, _ = x.shape
        x = x.reshape(batch, time, spatial, self.heads, self.head_dim)
        return x.permute(0, 3, 2, 1, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError("TemporalSelfAttention expects (B, T, S, C).")

        residual_tokens = self.self_subtract(x)
        q, k = self.to_qk(residual_tokens).chunk(2, dim=-1)
        v = self.to_v(x)

        q = self._split_heads(q)
        k = self._split_heads(k)
        v = self._split_heads(v)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attention = scores.softmax(dim=-1)
        if self.store_attention:
            self.last_attention = attention
            if attention.requires_grad:
                attention.retain_grad()

        out = torch.matmul(attention, v)
        out = out.permute(0, 3, 2, 1, 4).contiguous()
        batch, time, spatial, _, _ = out.shape
        out = out.reshape(batch, time, spatial, self.dim)
        return self.proj(out)
