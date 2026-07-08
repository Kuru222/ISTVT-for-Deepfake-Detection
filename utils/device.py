"""Device and dataloader worker helpers."""

from __future__ import annotations

import os

import torch


def get_device(device_arg: str | None = None) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def worker_count(num_workers: int | None = None) -> int:
    if num_workers is not None:
        return num_workers
    return min(4, os.cpu_count() or 1)
