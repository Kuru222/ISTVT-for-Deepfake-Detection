"""Heatmap overlay and video writing helpers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def overlay_heatmap(image_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heatmap = np.clip(heatmap, 0.0, 1.0)
    colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * image_rgb.astype(np.float32) + alpha * colored.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def write_heatmap_video(
    frames_rgb: list[np.ndarray],
    heatmaps: np.ndarray,
    output_path: str | Path,
    fps: float = 4.0,
    alpha: float = 0.45,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames_rgb[0].shape[:2]
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Unable to open video writer: {output_path}")
    for frame, heatmap in zip(frames_rgb, heatmaps):
        overlay = overlay_heatmap(frame, heatmap, alpha=alpha)
        writer.write(cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    writer.release()
