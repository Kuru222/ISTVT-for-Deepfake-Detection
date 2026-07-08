"""Xception entry-flow feature extractor used by ISTVT."""

from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path
from typing import Mapping

import torch
from torch import nn


class SeparableConv2d(nn.Module):
    """Depthwise separable convolution from Xception."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            bias=bias,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class XceptionBlock(nn.Module):
    """Entry-flow residual block from the Xception architecture."""

    def __init__(
        self,
        in_filters: int,
        out_filters: int,
        reps: int,
        strides: int = 1,
        start_with_relu: bool = True,
        grow_first: bool = True,
    ) -> None:
        super().__init__()
        if out_filters != in_filters or strides != 1:
            self.skip = nn.Conv2d(in_filters, out_filters, kernel_size=1, stride=strides, bias=False)
            self.skip_bn = nn.BatchNorm2d(out_filters)
        else:
            self.skip = None
            self.skip_bn = None

        layers: list[nn.Module] = []
        filters = in_filters
        if grow_first:
            layers.extend(
                [
                    nn.ReLU(inplace=not start_with_relu),
                    SeparableConv2d(in_filters, out_filters, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_filters),
                ]
            )
            filters = out_filters

        for _ in range(reps - 1):
            layers.extend(
                [
                    nn.ReLU(inplace=True),
                    SeparableConv2d(filters, filters, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(filters),
                ]
            )

        if not grow_first:
            layers.extend(
                [
                    nn.ReLU(inplace=True),
                    SeparableConv2d(in_filters, out_filters, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_filters),
                ]
            )

        if not start_with_relu:
            layers = layers[1:]
        if strides != 1:
            layers.append(nn.MaxPool2d(kernel_size=3, stride=strides, padding=1))
        self.rep = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.rep(x)
        if self.skip is not None and self.skip_bn is not None:
            residual = self.skip_bn(self.skip(residual))
        return x + residual


class XceptionEntryFlow(nn.Module):
    """Entry flow of Xception ending at a 19x19x728 map for 300x300 input."""

    def __init__(self, init_weights: bool = True) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.block1 = XceptionBlock(64, 128, reps=2, strides=2, start_with_relu=False)
        self.block2 = XceptionBlock(128, 256, reps=2, strides=2, start_with_relu=True)
        self.block3 = XceptionBlock(256, 728, reps=2, strides=2, start_with_relu=True)
        if init_weights:
            self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                fan_out = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
                module.weight.data.normal_(0.0, math.sqrt(2.0 / fan_out))
            elif isinstance(module, nn.BatchNorm2d):
                module.weight.data.fill_(1.0)
                module.bias.data.zero_()

    def load_xception_entry_state(self, state_dict: Mapping[str, torch.Tensor]) -> None:
        own_state = self.state_dict()
        filtered: OrderedDict[str, torch.Tensor] = OrderedDict()
        for key, value in state_dict.items():
            clean_key = key
            for prefix in ("module.", "model."):
                if clean_key.startswith(prefix):
                    clean_key = clean_key[len(prefix) :]
            clean_key = clean_key.replace("skipbn", "skip_bn")
            if clean_key in own_state and own_state[clean_key].shape == value.shape:
                filtered[clean_key] = value
        self.load_state_dict(filtered, strict=False)

    def load_xception_entry_checkpoint(self, path: str | Path) -> None:
        checkpoint = torch.load(path, map_location="cpu")
        state_dict = checkpoint.get("state_dict", checkpoint)
        self.load_xception_entry_state(state_dict)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.block1(x)
        x = self.block2(x)
        return self.block3(x)
