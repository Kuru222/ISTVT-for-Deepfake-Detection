"""Generate ISTVT spatial and temporal heatmap videos."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from datasets import FaceAligner, read_consecutive_frames
from engine import build_model
from utils import add_config_arguments, config_from_args, get_device, load_checkpoint
from visualization import ISTVTLRP, write_heatmap_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize ISTVT heatmaps.")
    add_config_arguments(parser)
    parser.add_argument("--video", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--start-frame", type=int, default=None)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-face-detection", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mappings = {
        "output_dir": "visualization.output_dir",
        "start_frame": "visualization.start_frame",
        "fps": "visualization.fps",
        "alpha": "visualization.alpha",
    }
    config = config_from_args(args, mappings)
    if args.no_face_detection:
        config["data"]["detect_faces"] = False
    device = get_device(args.device)
    model = build_model(config, device=device, data_parallel=False)
    load_checkpoint(model, args.checkpoint, strict=True)
    model.eval()

    frames_per_clip = int(config["model"]["frames"])
    frames = read_consecutive_frames(args.video, start=int(config["visualization"]["start_frame"]), num_frames=frames_per_clip)
    aligner = FaceAligner(
        image_size=int(config["model"]["image_size"]),
        detect_faces=bool(config["data"].get("detect_faces", True)),
        device=device if device.type == "cuda" else None,
    )
    video_tensor, crops = aligner.process(frames, return_images=True)
    video_tensor = video_tensor.unsqueeze(0).to(device)
    heatmaps = ISTVTLRP(model).generate(video_tensor)
    output_dir = Path(config["visualization"]["output_dir"])
    spatial_path = output_dir / "heatmap_spatial.mp4"
    temporal_path = output_dir / "heatmap_temporal.mp4"
    write_heatmap_video(
        crops,
        heatmaps.spatial[0].cpu().numpy(),
        spatial_path,
        fps=float(config["visualization"]["fps"]),
        alpha=float(config["visualization"]["alpha"]),
    )
    write_heatmap_video(
        crops,
        heatmaps.temporal[0].cpu().numpy(),
        temporal_path,
        fps=float(config["visualization"]["fps"]),
        alpha=float(config["visualization"]["alpha"]),
    )
    print(spatial_path)
    print(temporal_path)


if __name__ == "__main__":
    main()
