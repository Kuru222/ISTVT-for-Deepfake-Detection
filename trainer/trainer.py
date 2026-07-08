"""High-level trainer for ISTVT."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from torch.cuda.amp import GradScaler

from engine import (
    WarmupCosineScheduler,
    build_dataset,
    build_loader,
    build_model,
    build_train_val_records,
    evaluate,
    train_one_epoch,
)
from losses import build_bce_loss
from utils import (
    checkpoint_state,
    load_checkpoint,
    save_checkpoint,
    save_config,
    save_json,
    set_seed,
)

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # pragma: no cover
    SummaryWriter = None


class ISTVTTrainer:
    """Train and validate ISTVT from a YAML config dictionary."""

    def __init__(self, config: dict[str, Any], device: torch.device) -> None:
        self.config = config
        self.device = device
        self.training_cfg = config["training"]
        self.eval_cfg = config["evaluation"]
        self.output_dir = Path(self.training_cfg["output_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        set_seed(int(config.get("seed", 1337)), deterministic=bool(config.get("deterministic", True)))
        save_config(config, self.output_dir / "config.yaml")

        train_records, val_records = build_train_val_records(config)
        mtcnn_device = None
        train_dataset = build_dataset(train_records, config, training=True, enumerate_clips=False, device=mtcnn_device)
        val_dataset = build_dataset(val_records, config, training=False, enumerate_clips=True, device=mtcnn_device)
        self.train_loader = build_loader(
            train_dataset,
            batch_size=int(self.training_cfg["batch_size"]),
            num_workers=self.training_cfg.get("num_workers"),
            device=device,
            shuffle=True,
        )
        self.val_loader = build_loader(
            val_dataset,
            batch_size=int(self.eval_cfg.get("batch_size") or self.training_cfg["batch_size"]),
            num_workers=self.eval_cfg.get("num_workers", self.training_cfg.get("num_workers")),
            device=device,
            shuffle=False,
        )

        self.model = build_model(
            config,
            device=device,
            data_parallel=bool(self.training_cfg.get("data_parallel", True)),
        )
        self.criterion = build_bce_loss()
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=float(self.training_cfg["learning_rate"]),
            momentum=float(self.training_cfg.get("momentum", 0.9)),
            weight_decay=float(self.training_cfg.get("weight_decay", 0.0)),
        )
        accumulation_steps = max(1, int(self.training_cfg.get("accumulation_steps", 1)))
        updates_per_epoch = max(1, math.ceil(len(self.train_loader) / accumulation_steps))
        total_steps = max(1, int(self.training_cfg["epochs"]) * updates_per_epoch)
        warmup_steps = max(1, int(self.training_cfg.get("warmup_epochs", 5)) * updates_per_epoch)
        self.scheduler = WarmupCosineScheduler(
            self.optimizer,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
        )
        self.use_amp = device.type == "cuda" and bool(self.training_cfg.get("amp", True))
        self.scaler = GradScaler(enabled=self.use_amp)
        self.start_epoch = 1
        self.monitor = str(self.training_cfg.get("monitor", "accuracy"))
        self.monitor_mode = str(self.training_cfg.get("monitor_mode", "max")).lower()
        self.best_metric = float("-inf") if self.monitor_mode == "max" else float("inf")
        self.writer = self._build_tensorboard_writer()
        self.wandb_run = self._build_wandb_run()

    def _build_tensorboard_writer(self):
        if not self.config.get("logging", {}).get("tensorboard", True) or SummaryWriter is None:
            return None
        return SummaryWriter(log_dir=str(self.output_dir / "tensorboard"))

    def _build_wandb_run(self):
        logging_cfg = self.config.get("logging", {})
        if not logging_cfg.get("wandb", False):
            return None
        try:
            import wandb
        except ImportError:
            return None
        return wandb.init(
            project=logging_cfg.get("wandb_project", "istvt"),
            name=logging_cfg.get("wandb_run_name"),
            config=self.config,
        )

    def resume(self, checkpoint_path: str | Path) -> None:
        checkpoint = load_checkpoint(
            self.model,
            checkpoint_path,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            strict=True,
        )
        self.start_epoch = int(checkpoint.get("epoch", 0)) + 1
        self.best_metric = float(checkpoint.get("best_metric", self.best_metric))

    def _is_improved(self, value: float) -> bool:
        if self.monitor_mode == "min":
            return value < self.best_metric
        return value > self.best_metric

    def _log_metrics(self, prefix: str, metrics: dict[str, float], epoch: int) -> None:
        if self.writer is not None:
            for key, value in metrics.items():
                self.writer.add_scalar(f"{prefix}/{key}", value, epoch)
        if self.wandb_run is not None:
            self.wandb_run.log({f"{prefix}/{key}": value for key, value in metrics.items()}, step=epoch)

    def _save_state(self, epoch: int, path: Path) -> None:
        state = checkpoint_state(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            epoch=epoch,
            best_metric=self.best_metric,
            config=self.config,
        )
        save_checkpoint(state, path)

    def fit(self) -> None:
        patience = int(self.training_cfg.get("early_stopping_patience", 0) or 0)
        bad_epochs = 0
        for epoch in range(self.start_epoch, int(self.training_cfg["epochs"]) + 1):
            train_metrics = train_one_epoch(
                model=self.model,
                loader=self.train_loader,
                criterion=self.criterion,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
                device=self.device,
                epoch=epoch,
                accumulation_steps=int(self.training_cfg.get("accumulation_steps", 1)),
                grad_clip_norm=float(self.training_cfg.get("grad_clip_norm", 0.0) or 0.0),
                use_amp=self.use_amp,
            )
            val_result = evaluate(
                model=self.model,
                loader=self.val_loader,
                criterion=self.criterion,
                device=self.device,
                use_amp=self.use_amp,
                threshold=float(self.eval_cfg.get("threshold", 0.5)),
                description="val",
            )
            val_metrics = val_result.metrics
            self._log_metrics("train", train_metrics, epoch)
            self._log_metrics("val", val_metrics, epoch)
            save_json(
                {"epoch": epoch, "train": train_metrics, "val": val_metrics},
                self.output_dir / f"metrics_epoch_{epoch:03d}.json",
            )

            current = float(val_metrics[self.monitor])
            improved = self._is_improved(current)
            if improved:
                self.best_metric = current
                bad_epochs = 0
                self._save_state(epoch, self.output_dir / "best.pth")
            else:
                bad_epochs += 1
            self._save_state(epoch, self.output_dir / "last.pth")

            print(
                f"epoch {epoch:03d} "
                f"train_loss={train_metrics['loss']:.4f} "
                f"val_loss={val_metrics['loss']:.4f} "
                f"val_acc={val_metrics['accuracy']:.4f} "
                f"val_auroc={val_metrics['auroc']:.4f} "
                f"lr={train_metrics['lr']:.7f}"
            )
            if patience > 0 and bad_epochs >= patience:
                print(f"early stopping after {bad_epochs} epochs without {self.monitor} improvement")
                break

        if self.writer is not None:
            self.writer.close()
        if self.wandb_run is not None:
            self.wandb_run.finish()
