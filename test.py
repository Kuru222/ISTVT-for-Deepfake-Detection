"""Evaluate ISTVT on a dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from engine import build_dataset, build_eval_records, build_loader, build_model, evaluate
from evaluation import save_evaluation_artifacts
from losses import build_bce_loss
from utils import add_config_arguments, config_from_args, get_device, load_checkpoint, save_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test ISTVT.")
    add_config_arguments(parser)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--test-manifest", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--clip-stride", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-face-detection", action="store_true")
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    mappings = {
        "dataset": "data.dataset",
        "data_root": "data.data_root",
        "manifest": "data.manifest",
        "test_manifest": "data.test_manifest",
        "cache_dir": "data.cache_dir",
        "output_dir": "evaluation.output_dir",
        "batch_size": "evaluation.batch_size",
        "clip_stride": "data.clip_stride",
        "num_workers": "evaluation.num_workers",
    }
    config = config_from_args(args, mappings)
    if args.no_amp:
        config["evaluation"]["amp"] = False
    if args.no_face_detection:
        config["data"]["detect_faces"] = False
    device = get_device(args.device)
    records = build_eval_records(config)
    dataset = build_dataset(records, config, training=False, enumerate_clips=True, device=None)
    loader = build_loader(
        dataset,
        batch_size=int(config["evaluation"]["batch_size"]),
        num_workers=config["evaluation"].get("num_workers"),
        device=device,
        shuffle=False,
    )
    model = build_model(config, device=device, data_parallel=False)
    load_checkpoint(model, args.checkpoint, strict=True)
    criterion = build_bce_loss()
    use_amp = device.type == "cuda" and bool(config["evaluation"].get("amp", True))
    result = evaluate(
        model,
        loader,
        criterion,
        device=device,
        use_amp=use_amp,
        threshold=float(config["evaluation"].get("threshold", 0.5)),
        description="test",
    )
    output_dir = Path(config["evaluation"]["output_dir"])
    metrics = save_evaluation_artifacts(
        result.clip_rows,
        output_dir,
        threshold=float(config["evaluation"].get("threshold", 0.5)),
    )
    save_config(config, output_dir / "config.yaml")
    for key, value in metrics["video"].items():
        print(f"video_{key}: {value:.6f}")


if __name__ == "__main__":
    main()
