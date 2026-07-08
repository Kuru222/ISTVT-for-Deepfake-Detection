"""Train ISTVT."""

from __future__ import annotations

import argparse

from trainer import ISTVTTrainer
from utils import add_config_arguments, config_from_args, get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ISTVT.")
    add_config_arguments(parser)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--train-manifest", default=None)
    parser.add_argument("--val-manifest", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--accumulation-steps", type=int, default=None)
    parser.add_argument("--grad-clip-norm", type=float, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-face-detection", action="store_true")
    parser.add_argument("--no-data-parallel", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mappings = {
        "dataset": "data.dataset",
        "data_root": "data.data_root",
        "manifest": "data.manifest",
        "train_manifest": "data.train_manifest",
        "val_manifest": "data.val_manifest",
        "cache_dir": "data.cache_dir",
        "output_dir": "training.output_dir",
        "epochs": "training.epochs",
        "batch_size": "training.batch_size",
        "num_workers": "training.num_workers",
        "learning_rate": "training.learning_rate",
        "accumulation_steps": "training.accumulation_steps",
        "grad_clip_norm": "training.grad_clip_norm",
    }
    config = config_from_args(args, mappings)
    if args.no_amp:
        config["training"]["amp"] = False
    if args.no_face_detection:
        config["data"]["detect_faces"] = False
    if args.no_data_parallel:
        config["training"]["data_parallel"] = False
    device = get_device(args.device)
    trainer = ISTVTTrainer(config, device=device)
    if args.resume:
        trainer.resume(args.resume)
    trainer.fit()


if __name__ == "__main__":
    main()
