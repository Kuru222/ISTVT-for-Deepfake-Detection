"""Run ISTVT inference on one video."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.cuda.amp import autocast

from datasets import FaceAligner, read_consecutive_frames, video_frame_count
from engine import build_model
from utils import add_config_arguments, config_from_args, get_device, load_checkpoint, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ISTVT single-video inference.")
    add_config_arguments(parser)
    parser.add_argument("--video", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--clip-stride", type=int, default=None)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-face-detection", action="store_true")
    return parser.parse_args()


def clip_starts(video_path: str | Path, frames: int, max_clips: int, clip_stride: int) -> list[int]:
    count = video_frame_count(video_path)
    max_start = max(0, count - frames)
    starts = list(range(0, max_start + 1, max(1, clip_stride))) or [0]
    if len(starts) > max_clips:
        indices = np.linspace(0, len(starts) - 1, max_clips).round().astype(int)
        starts = [starts[index] for index in sorted(set(indices.tolist()))]
    return starts


@torch.no_grad()
def main() -> None:
    args = parse_args()
    mappings = {
        "max_clips": "inference.max_clips",
        "clip_stride": "inference.clip_stride",
    }
    config = config_from_args(args, mappings)
    if args.no_amp:
        config["evaluation"]["amp"] = False
    if args.no_face_detection:
        config["data"]["detect_faces"] = False
    device = get_device(args.device)
    model = build_model(config, device=device, data_parallel=False)
    load_checkpoint(model, args.checkpoint, strict=True)
    model.eval()

    frames_per_clip = int(config["model"]["frames"])
    starts = clip_starts(
        args.video,
        frames=frames_per_clip,
        max_clips=int(config["inference"]["max_clips"]),
        clip_stride=int(config["inference"]["clip_stride"]),
    )
    aligner = FaceAligner(
        image_size=int(config["model"]["image_size"]),
        detect_faces=bool(config["data"].get("detect_faces", True)),
        device=None,
    )
    use_amp = device.type == "cuda" and bool(config["evaluation"].get("amp", True))
    probabilities: list[float] = []
    for start in starts:
        frames = read_consecutive_frames(args.video, start=start, num_frames=frames_per_clip)
        video_tensor = aligner.process(frames).unsqueeze(0).to(device)
        with autocast(enabled=use_amp):
            logits = model(video_tensor).squeeze(1)
        probabilities.append(float(torch.sigmoid(logits)[0].cpu()))
    fake_probability = float(np.mean(probabilities))
    threshold = float(config["inference"].get("threshold", 0.5))
    prediction = "fake" if fake_probability >= threshold else "real"
    payload = {
        "video": str(args.video),
        "prediction": prediction,
        "probability_fake": fake_probability,
        "num_clips": len(probabilities),
        "clip_starts": starts,
        "threshold": threshold,
    }
    print(f"prediction: {prediction}")
    print(f"probability_fake: {fake_probability:.6f}")
    if args.output:
        save_json(payload, args.output)


if __name__ == "__main__":
    main()
