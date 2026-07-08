"""Training and evaluation loops for ISTVT."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from evaluation import aggregate_video_predictions, metrics_from_rows


@dataclass
class EvaluationResult:
    metrics: dict[str, float]
    clip_rows: list[dict[str, Any]]
    loss: float


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: GradScaler,
    device: torch.device,
    epoch: int,
    accumulation_steps: int,
    grad_clip_norm: float | None,
    use_amp: bool,
) -> dict[str, float]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    accumulation_steps = max(1, accumulation_steps)
    running_loss = 0.0
    rows: list[dict[str, Any]] = []

    progress = tqdm(loader, desc=f"train {epoch}", leave=False)
    for step, batch in enumerate(progress, start=1):
        videos = batch["video"].to(device, non_blocking=True)
        targets = batch["label"].to(device, non_blocking=True)
        with autocast(enabled=use_amp):
            logits = model(videos).squeeze(1)
            loss = criterion(logits, targets)
            scaled_loss = loss / accumulation_steps

        scaler.scale(scaled_loss).backward()
        if step % accumulation_steps == 0 or step == len(loader):
            if grad_clip_norm and grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

        running_loss += float(loss.item()) * videos.shape[0]
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        labels = targets.detach().cpu().numpy()
        for index, prob in enumerate(probs):
            rows.append(
                {
                    "video_id": str(batch["video_id"][index]),
                    "path": str(batch["path"][index]),
                    "start": int(batch["start"][index]),
                    "clip_len": int(batch["clip_len"][index]),
                    "label": int(labels[index]),
                    "probability_fake": float(prob),
                }
            )
        progress.set_postfix(loss=f"{float(loss.item()):.4f}")

    video_rows = aggregate_video_predictions(rows)
    metrics = metrics_from_rows(video_rows)
    metrics["loss"] = running_loss / max(1, len(loader.dataset))
    metrics["lr"] = optimizer.param_groups[0]["lr"]
    return metrics


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    use_amp: bool,
    threshold: float = 0.5,
    description: str = "eval",
) -> EvaluationResult:
    model.eval()
    running_loss = 0.0
    clip_rows: list[dict[str, Any]] = []
    for batch in tqdm(loader, desc=description, leave=False):
        videos = batch["video"].to(device, non_blocking=True)
        targets = batch["label"].to(device, non_blocking=True)
        with autocast(enabled=use_amp):
            logits = model(videos).squeeze(1)
            loss = criterion(logits, targets)
        running_loss += float(loss.item()) * videos.shape[0]
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        labels = targets.detach().cpu().numpy()
        for index, prob in enumerate(probs):
            clip_rows.append(
                {
                    "video_id": str(batch["video_id"][index]),
                    "path": str(batch["path"][index]),
                    "start": int(batch["start"][index]),
                    "clip_len": int(batch["clip_len"][index]),
                    "label": int(labels[index]),
                    "probability_fake": float(prob),
                }
            )
    video_rows = aggregate_video_predictions(clip_rows)
    metrics = metrics_from_rows(video_rows, threshold=threshold)
    loss_value = running_loss / max(1, len(loader.dataset))
    metrics["loss"] = loss_value
    return EvaluationResult(metrics=metrics, clip_rows=clip_rows, loss=loss_value)
