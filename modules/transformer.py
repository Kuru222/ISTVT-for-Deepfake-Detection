"""Transformer block with temporal-first decomposed spatial-temporal attention."""

from __future__ import annotations

import torch
from torch import nn

from attention import SpatialSelfAttention, TemporalSelfAttention


class FeedForward(nn.Module):
    """Transformer feed-forward network."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DecomposedSTTransformerBlock(nn.Module):
    """ISTVT transformer block.

    The paper-selected decomposed attention applies temporal self-attention
    first, then spatial self-attention, then one residual add around the
    decomposed attention unit as shown in Fig. 2. The self-subtract mechanism
    lives inside temporal attention.
    """

    def __init__(
        self,
        dim: int = 728,
        heads: int = 8,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
        store_attention: bool = True,
    ) -> None:
        super().__init__()
        self.norm_temporal = nn.LayerNorm(dim)
        self.temporal_attention = TemporalSelfAttention(
            dim=dim,
            heads=heads,
            dropout=dropout,
            store_attention=store_attention,
        )
        self.norm_spatial = nn.LayerNorm(dim)
        self.spatial_attention = SpatialSelfAttention(
            dim=dim,
            heads=heads,
            dropout=dropout,
            store_attention=store_attention,
        )
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim=dim, hidden_dim=dim * mlp_ratio, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attention = self.temporal_attention(self.norm_temporal(x))
        attention = self.spatial_attention(self.norm_spatial(attention))
        x = x + attention
        return x + self.ffn(self.norm_ffn(x))
