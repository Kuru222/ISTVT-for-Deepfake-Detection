"""Interpretable Spatial-Temporal Video Transformer."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from modules import BinaryPredictionHead, DecomposedSTTransformerBlock, XceptionEntryFlow


class ISTVT(nn.Module):
    """Faithful PyTorch implementation of the ISTVT architecture.

    The paper uses six 300x300 face crops. Xception entry flow converts each
    frame to a 19x19x728 feature map. Each 1x1 feature vector is used directly
    as a token, then spatial and temporal classification tokens are added.
    The final fake logit comes from ``O[:, 0, 0, :]``.
    """

    def __init__(
        self,
        frames: int = 6,
        image_size: int = 300,
        feature_dim: int = 728,
        feature_map_size: int = 19,
        depth: int = 12,
        heads: int = 8,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
        embedding_dropout: float = 0.0,
        store_attention: bool = True,
    ) -> None:
        super().__init__()
        if feature_dim % heads != 0:
            raise ValueError("feature_dim must be divisible by heads.")
        self.frames = frames
        self.image_size = image_size
        self.feature_dim = feature_dim
        self.feature_map_size = feature_map_size
        self.num_patches = feature_map_size * feature_map_size

        self.feature_extractor = XceptionEntryFlow()
        self.spatial_cls_token = nn.Parameter(torch.zeros(1, frames, 1, feature_dim))
        self.temporal_cls_token = nn.Parameter(torch.zeros(1, 1, self.num_patches + 1, feature_dim))
        self.pos_embedding = nn.Parameter(torch.zeros(1, frames + 1, self.num_patches + 1, feature_dim))
        self.embedding_dropout = nn.Dropout(embedding_dropout)

        self.blocks = nn.ModuleList(
            [
                DecomposedSTTransformerBlock(
                    dim=feature_dim,
                    heads=heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    store_attention=store_attention,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(feature_dim)
        self.head = BinaryPredictionHead(feature_dim)
        self._init_tokens()

    def _init_tokens(self) -> None:
        nn.init.trunc_normal_(self.spatial_cls_token, std=0.02)
        nn.init.trunc_normal_(self.temporal_cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "ISTVT":
        model_cfg = config.get("model", config)
        return cls(
            frames=int(model_cfg.get("frames", 6)),
            image_size=int(model_cfg.get("image_size", 300)),
            feature_dim=int(model_cfg.get("feature_dim", 728)),
            feature_map_size=int(model_cfg.get("feature_map_size", 19)),
            depth=int(model_cfg.get("depth", 12)),
            heads=int(model_cfg.get("heads", 8)),
            mlp_ratio=int(model_cfg.get("mlp_ratio", 4)),
            dropout=float(model_cfg.get("dropout", 0.0)),
            embedding_dropout=float(model_cfg.get("embedding_dropout", 0.0)),
            store_attention=bool(model_cfg.get("store_attention", True)),
        )

    def extract_feature_maps(self, video: torch.Tensor) -> torch.Tensor:
        """Return feature maps with shape ``(B, T, 728, 19, 19)``."""

        if video.ndim != 5:
            raise ValueError("Expected video tensor with shape (B, T, C, H, W).")
        batch, frames, channels, height, width = video.shape
        if frames != self.frames:
            raise ValueError(f"ISTVT expects exactly {self.frames} frames, received {frames}.")
        if height != self.image_size or width != self.image_size:
            raise ValueError(f"ISTVT expects {self.image_size}x{self.image_size} inputs.")
        x = video.reshape(batch * frames, channels, height, width)
        features = self.feature_extractor(x)
        _, channels_out, feat_h, feat_w = features.shape
        if channels_out != self.feature_dim or feat_h != self.feature_map_size or feat_w != self.feature_map_size:
            raise RuntimeError(
                "Xception entry flow produced an unexpected feature map: "
                f"{tuple(features.shape)}"
            )
        return features.reshape(batch, frames, channels_out, feat_h, feat_w)

    def tokenize(self, feature_maps: torch.Tensor) -> torch.Tensor:
        """Split 1x1 patches, flatten them, and add ISTVT classification tokens."""

        if feature_maps.ndim != 5:
            raise ValueError("Expected feature maps with shape (B, T, C, H, W).")
        batch, frames, channels, height, width = feature_maps.shape
        if frames != self.frames:
            raise ValueError(f"Expected {self.frames} feature-map frames, received {frames}.")
        if channels != self.feature_dim or height != self.feature_map_size or width != self.feature_map_size:
            raise ValueError("Feature maps do not match the configured ISTVT token shape.")

        tokens = feature_maps.permute(0, 1, 3, 4, 2).contiguous()
        tokens = tokens.reshape(batch, frames, height * width, channels)
        spatial_cls = self.spatial_cls_token.expand(batch, -1, -1, -1)
        tokens = torch.cat((spatial_cls, tokens), dim=2)
        temporal_cls = self.temporal_cls_token.expand(batch, -1, -1, -1)
        tokens = torch.cat((temporal_cls, tokens), dim=1)
        tokens = tokens + self.pos_embedding
        return self.embedding_dropout(tokens)

    def forward_features(self, video: torch.Tensor) -> torch.Tensor:
        x = self.extract_feature_maps(video)
        x = self.tokenize(x)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        tokens = self.forward_features(video)
        prediction_token = tokens[:, 0, 0, :]
        return self.head(prediction_token)


def build_istvt_from_config(config: dict[str, Any]) -> ISTVT:
    return ISTVT.from_config(config)
