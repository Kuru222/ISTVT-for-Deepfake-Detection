"""Metrics, aggregation, and artifact writers for ISTVT evaluation."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn import metrics

from utils import save_json


def compute_binary_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    labels = labels.astype(np.int64)
    probabilities = probabilities.astype(np.float64)
    predictions = (probabilities >= threshold).astype(np.int64)
    output = {
        "accuracy": float(metrics.accuracy_score(labels, predictions)),
        "precision": float(metrics.precision_score(labels, predictions, zero_division=0)),
        "recall": float(metrics.recall_score(labels, predictions, zero_division=0)),
        "f1": float(metrics.f1_score(labels, predictions, zero_division=0)),
    }
    if len(np.unique(labels)) == 2:
        output["auroc"] = float(metrics.roc_auc_score(labels, probabilities))
    else:
        output["auroc"] = float("nan")
    tn, fp, fn, tp = metrics.confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    output.update({"tn": float(tn), "fp": float(fp), "fn": float(fn), "tp": float(tp)})
    return output


def aggregate_video_predictions(clip_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_video: dict[str, list[float]] = defaultdict(list)
    labels_by_video: dict[str, int] = {}
    paths_by_video: dict[str, str] = {}
    for row in clip_rows:
        video_id = str(row["video_id"])
        by_video[video_id].append(float(row["probability_fake"]))
        labels_by_video[video_id] = int(row["label"])
        paths_by_video[video_id] = str(row["path"])
    return [
        {
            "video_id": video_id,
            "path": paths_by_video[video_id],
            "label": labels_by_video[video_id],
            "probability_fake": float(np.mean(by_video[video_id])),
            "num_clips": len(by_video[video_id]),
        }
        for video_id in sorted(by_video)
    ]


def aggregate_frame_predictions(clip_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_frame: dict[tuple[str, int], list[float]] = defaultdict(list)
    labels_by_frame: dict[tuple[str, int], int] = {}
    paths_by_frame: dict[tuple[str, int], str] = {}
    for row in clip_rows:
        video_id = str(row["video_id"])
        start = int(row["start"])
        clip_len = int(row["clip_len"])
        for frame_index in range(start, start + clip_len):
            key = (video_id, frame_index)
            by_frame[key].append(float(row["probability_fake"]))
            labels_by_frame[key] = int(row["label"])
            paths_by_frame[key] = str(row["path"])
    return [
        {
            "video_id": video_id,
            "path": paths_by_frame[(video_id, frame_index)],
            "frame_index": frame_index,
            "label": labels_by_frame[(video_id, frame_index)],
            "probability_fake": float(np.mean(by_frame[(video_id, frame_index)])),
            "num_clips": len(by_frame[(video_id, frame_index)]),
        }
        for video_id, frame_index in sorted(by_frame)
    ]


def metrics_from_rows(rows: list[dict[str, Any]], threshold: float = 0.5) -> dict[str, float]:
    labels = np.array([int(row["label"]) for row in rows])
    probs = np.array([float(row["probability_fake"]) for row in rows])
    return compute_binary_metrics(labels, probs, threshold=threshold)


def write_rows(rows: list[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_roc_curve(rows: list[dict[str, Any]], output_dir: str | Path) -> None:
    labels = np.array([int(row["label"]) for row in rows])
    probabilities = np.array([float(row["probability_fake"]) for row in rows])
    if len(np.unique(labels)) < 2:
        return
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fpr, tpr, thresholds = metrics.roc_curve(labels, probabilities)
    auc = metrics.auc(fpr, tpr)
    write_rows(
        [
            {"fpr": float(f), "tpr": float(t), "threshold": float(th)}
            for f, t, th in zip(fpr, tpr, thresholds)
        ],
        output_dir / "roc_curve.csv",
    )
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, label=f"AUROC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png", dpi=200)
    plt.close()


def save_confusion_matrix(rows: list[dict[str, Any]], output_dir: str | Path, threshold: float = 0.5) -> None:
    labels = np.array([int(row["label"]) for row in rows])
    probabilities = np.array([float(row["probability_fake"]) for row in rows])
    predictions = (probabilities >= threshold).astype(np.int64)
    matrix = metrics.confusion_matrix(labels, predictions, labels=[0, 1])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(
        {
            "labels": ["real", "fake"],
            "matrix": matrix.astype(int).tolist(),
            "threshold": threshold,
        },
        output_dir / "confusion_matrix.json",
    )
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], labels=["real", "fake"])
    ax.set_yticks([0, 1], labels=["real", "fake"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(int(matrix[i, j])), ha="center", va="center")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=200)
    plt.close(fig)


def save_evaluation_artifacts(
    clip_rows: list[dict[str, Any]],
    output_dir: str | Path,
    threshold: float = 0.5,
) -> dict[str, dict[str, float]]:
    output_dir = Path(output_dir)
    video_rows = aggregate_video_predictions(clip_rows)
    frame_rows = aggregate_frame_predictions(clip_rows)
    metrics_payload = {
        "video": metrics_from_rows(video_rows, threshold=threshold),
        "clip": metrics_from_rows(clip_rows, threshold=threshold),
        "frame": metrics_from_rows(frame_rows, threshold=threshold),
    }
    save_json(metrics_payload, output_dir / "metrics.json")
    write_rows(clip_rows, output_dir / "clip_predictions.csv")
    write_rows(video_rows, output_dir / "video_predictions.csv")
    write_rows(frame_rows, output_dir / "frame_predictions.csv")
    save_roc_curve(video_rows, output_dir)
    save_confusion_matrix(video_rows, output_dir, threshold=threshold)
    return metrics_payload
