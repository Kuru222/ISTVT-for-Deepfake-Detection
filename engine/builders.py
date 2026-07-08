"""Factories for models, records, datasets, and dataloaders."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader

from datasets import ISTVTVideoDataset, load_manifest, make_records, split_records
from models import ISTVT
from utils import worker_count


def build_model(config: dict[str, Any], device: torch.device, data_parallel: bool = True) -> torch.nn.Module:
    model = ISTVT.from_config(config)
    model.to(device)
    if data_parallel and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    return model


def build_train_val_records(config: dict[str, Any]) -> tuple[list, list]:
    data_cfg = config["data"]
    dataset = data_cfg["dataset"]
    if data_cfg.get("train_manifest"):
        train_records = load_manifest(data_cfg["train_manifest"], dataset)
        if data_cfg.get("val_manifest"):
            val_records = load_manifest(data_cfg["val_manifest"], dataset)
        else:
            train_records, val_records = split_records(
                train_records,
                val_ratio=float(data_cfg.get("val_ratio", 0.1)),
                seed=int(config.get("seed", 1337)),
            )
        return train_records, val_records

    records = make_records(dataset, data_root=data_cfg.get("data_root"), manifest=data_cfg.get("manifest"))
    train_records, val_records = split_records(
        records,
        val_ratio=float(data_cfg.get("val_ratio", 0.1)),
        seed=int(config.get("seed", 1337)),
    )
    if data_cfg.get("val_manifest"):
        val_records = load_manifest(data_cfg["val_manifest"], dataset)
    return train_records, val_records


def build_eval_records(config: dict[str, Any]) -> list:
    data_cfg = config["data"]
    manifest = data_cfg.get("test_manifest") or data_cfg.get("manifest")
    return make_records(data_cfg["dataset"], data_root=data_cfg.get("data_root"), manifest=manifest)


def build_dataset(
    records: list,
    config: dict[str, Any],
    training: bool,
    enumerate_clips: bool,
    device: torch.device | str | None,
) -> ISTVTVideoDataset:
    data_cfg = config["data"]
    model_cfg = config["model"]
    return ISTVTVideoDataset(
        records=records,
        clip_len=int(model_cfg.get("frames", 6)),
        image_size=int(model_cfg.get("image_size", 300)),
        training=training,
        enumerate_clips=enumerate_clips,
        clip_stride=int(data_cfg.get("clip_stride", 6)),
        detect_faces=bool(data_cfg.get("detect_faces", True)),
        device=device,
        seed=int(config.get("seed", 1337)),
        cache_dir=data_cfg.get("cache_dir"),
        augmentation=data_cfg.get("augmentation"),
        max_clips_per_video=data_cfg.get("max_clips_per_video"),
    )


def build_loader(
    dataset: ISTVTVideoDataset,
    batch_size: int,
    num_workers: int | None,
    device: torch.device,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=worker_count(num_workers),
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
