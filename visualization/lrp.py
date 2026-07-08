"""ISTVT spatial and temporal relevance propagation heatmaps."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class HeatmapResult:
    """Spatial and temporal heatmaps with shape ``(B, T, Hi, Wi)``."""

    spatial: torch.Tensor
    temporal: torch.Tensor


class ISTVTLRP:
    """Generate ISTVT heatmaps following the paper's Algorithm 1.

    The temporal attention maps have shape ``(B, N, HW + 1, T + 1, T + 1)``.
    The spatial attention maps have shape ``(B, N, T + 1, HW + 1, HW + 1)``.
    For each block, Eq. (4) adds the identity matrix to the positive
    head-averaged product of attention relevance and attention gradients, then
    Eq. (5) rolls these matrices through all transformer blocks.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model

    @staticmethod
    def _unwrap(model: torch.nn.Module) -> torch.nn.Module:
        return model.module if hasattr(model, "module") else model

    @staticmethod
    def _identity_like(attention_without_heads: torch.Tensor) -> torch.Tensor:
        size = attention_without_heads.shape[-1]
        eye = torch.eye(size, dtype=attention_without_heads.dtype, device=attention_without_heads.device)
        return eye.view(*([1] * (attention_without_heads.ndim - 2)), size, size)

    @classmethod
    def _attention_relevance(cls, attention: torch.Tensor) -> torch.Tensor:
        if attention.grad is None:
            raise RuntimeError("Attention gradients are missing. Run backward before relevance rollout.")
        relevance = (attention * attention.grad).mean(dim=1).clamp(min=0)
        return relevance + cls._identity_like(relevance)

    @staticmethod
    def _rollout(current: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        leading = current.shape[:-2]
        current_2d = current.reshape(-1, current.shape[-2], current.shape[-1])
        update_2d = update.reshape(-1, update.shape[-2], update.shape[-1])
        return torch.bmm(current_2d, update_2d).reshape(*leading, current.shape[-2], current.shape[-1])

    def _blocks(self) -> list[torch.nn.Module]:
        model = self._unwrap(self.model)
        if not hasattr(model, "blocks"):
            raise TypeError("ISTVTLRP expects an ISTVT model with a blocks attribute.")
        return list(model.blocks)

    @staticmethod
    def _normalize_per_frame(heatmap: torch.Tensor) -> torch.Tensor:
        flat = heatmap.flatten(start_dim=2)
        min_value = flat.min(dim=-1).values.view(heatmap.shape[0], heatmap.shape[1], 1, 1)
        max_value = flat.max(dim=-1).values.view(heatmap.shape[0], heatmap.shape[1], 1, 1)
        return (heatmap - min_value) / (max_value - min_value + 1e-8)

    def generate(
        self,
        video: torch.Tensor,
        target_index: int | None = None,
        normalize: bool = True,
    ) -> HeatmapResult:
        was_training = self.model.training
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        video = video.detach().clone().requires_grad_(True)
        logits = self.model(video)
        if logits.ndim == 1 or logits.shape[-1] == 1:
            target = logits.reshape(logits.shape[0], -1)[:, 0].sum()
        else:
            target = logits[:, 0 if target_index is None else target_index].sum()
        target.backward()

        blocks = self._blocks()
        first_temporal = blocks[0].temporal_attention.last_attention
        first_spatial = blocks[0].spatial_attention.last_attention
        if first_temporal is None or first_spatial is None:
            raise RuntimeError("Attention maps were not stored. Enable model.store_attention.")

        batch = first_temporal.shape[0]
        spatial_tokens = first_temporal.shape[2]
        temporal_tokens = first_temporal.shape[-1]
        device = first_temporal.device
        dtype = first_temporal.dtype
        temporal_eye = torch.eye(temporal_tokens, device=device, dtype=dtype)
        spatial_eye = torch.eye(spatial_tokens, device=device, dtype=dtype)
        temporal_rollout = temporal_eye.expand(batch, spatial_tokens, -1, -1).clone()
        spatial_rollout = spatial_eye.expand(batch, temporal_tokens, -1, -1).clone()

        for block in blocks:
            temporal_attention = block.temporal_attention.last_attention
            spatial_attention = block.spatial_attention.last_attention
            if temporal_attention is None or spatial_attention is None:
                raise RuntimeError("A transformer block did not store attention maps.")
            temporal_rollout = self._rollout(temporal_rollout, self._attention_relevance(temporal_attention))
            spatial_rollout = self._rollout(spatial_rollout, self._attention_relevance(spatial_attention))

        model = self._unwrap(self.model)
        fmap_size = int(model.feature_map_size)
        frames = int(model.frames)
        temporal_heatmap = temporal_rollout[:, 1:, 0, 1:].transpose(1, 2)
        spatial_heatmap = spatial_rollout[:, 1:, 0, 1:]
        temporal_heatmap = temporal_heatmap.reshape(video.shape[0], frames, fmap_size, fmap_size)
        spatial_heatmap = spatial_heatmap.reshape(video.shape[0], frames, fmap_size, fmap_size)
        temporal_heatmap = F.interpolate(temporal_heatmap, size=video.shape[-2:], mode="bilinear", align_corners=False)
        spatial_heatmap = F.interpolate(spatial_heatmap, size=video.shape[-2:], mode="bilinear", align_corners=False)
        if normalize:
            temporal_heatmap = self._normalize_per_frame(temporal_heatmap)
            spatial_heatmap = self._normalize_per_frame(spatial_heatmap)
        if was_training:
            self.model.train()
        return HeatmapResult(spatial=spatial_heatmap.detach(), temporal=temporal_heatmap.detach())
