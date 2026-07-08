"""Evaluation utilities for ISTVT."""

from .metrics import (
    aggregate_frame_predictions,
    aggregate_video_predictions,
    compute_binary_metrics,
    metrics_from_rows,
    save_confusion_matrix,
    save_evaluation_artifacts,
    save_roc_curve,
    write_rows,
)

__all__ = [
    "aggregate_frame_predictions",
    "aggregate_video_predictions",
    "compute_binary_metrics",
    "metrics_from_rows",
    "save_confusion_matrix",
    "save_evaluation_artifacts",
    "save_roc_curve",
    "write_rows",
]
