"""Video indexing, frame sampling, face alignment, augmentation, and caching."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


FRAMES = 6
IMAGE_SIZE = 300
NORMALIZE_MEAN = (0.5, 0.5, 0.5)
NORMALIZE_STD = (0.5, 0.5, 0.5)
VIDEO_EXTENSIONS = {".avi", ".mp4", ".mov", ".mkv", ".webm", ".m4v"}

DATASET_FACEFORENSICS = "faceforensics"
DATASET_CELEB_DF = "celebdf"
DATASET_DFDC = "dfdc"
DATASET_FACESHIFTER = "faceshifter"
DATASET_DEEPERFORENSICS = "deeperforensics"
SUPPORTED_DATASETS = (
    DATASET_FACEFORENSICS,
    DATASET_CELEB_DF,
    DATASET_DFDC,
    DATASET_FACESHIFTER,
    DATASET_DEEPERFORENSICS,
)


@dataclass(frozen=True)
class VideoRecord:
    """A labeled video path."""

    path: Path
    label: int
    video_id: str
    dataset: str


def canonical_dataset_name(name: str) -> str:
    cleaned = name.lower().replace("++", "").replace("-", "").replace("_", "")
    aliases = {
        "faceforensics": DATASET_FACEFORENSICS,
        "faceforensicspp": DATASET_FACEFORENSICS,
        "ff": DATASET_FACEFORENSICS,
        "ffpp": DATASET_FACEFORENSICS,
        "celebdf": DATASET_CELEB_DF,
        "celeb": DATASET_CELEB_DF,
        "dfdc": DATASET_DFDC,
        "faceshifter": DATASET_FACESHIFTER,
        "fsh": DATASET_FACESHIFTER,
        "deeperforensics": DATASET_DEEPERFORENSICS,
        "deeperforensics10": DATASET_DEEPERFORENSICS,
        "dfo": DATASET_DEEPERFORENSICS,
    }
    if cleaned not in aliases:
        raise ValueError(f"Unsupported dataset '{name}'. Supported: {SUPPORTED_DATASETS}.")
    return aliases[cleaned]


def _iter_video_files(root: Path) -> Iterable[Path]:
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
            yield path


def _label_from_path(path: Path, dataset: str) -> int | None:
    parts = {part.lower() for part in path.parts}
    joined = "/".join(part.lower() for part in path.parts)
    if dataset == DATASET_CELEB_DF:
        fake_markers = {"celeb-synthesis", "synthesis", "fake", "fakes"}
        real_markers = {"celeb-real", "youtube-real", "real", "original"}
    elif dataset == DATASET_DFDC:
        fake_markers = {"fake", "fakes", "manipulated"}
        real_markers = {"real", "original"}
    elif dataset == DATASET_FACESHIFTER:
        fake_markers = {"faceshifter", "fake", "fakes", "manipulated_sequences"}
        real_markers = {"original_sequences", "youtube", "real", "original"}
    elif dataset == DATASET_DEEPERFORENSICS:
        fake_markers = {"deeperforensics", "fake", "fakes", "manipulated_sequences"}
        real_markers = {"original_sequences", "youtube", "real", "original"}
    else:
        fake_markers = {
            "deepfakes",
            "faceswap",
            "face2face",
            "neuraltextures",
            "faceshifter",
            "deeperforensics",
            "manipulated_sequences",
            "fake",
            "fakes",
        }
        real_markers = {"original_sequences", "youtube", "real", "original"}
    if any(marker in parts or marker in joined for marker in fake_markers):
        return 1
    if any(marker in parts or marker in joined for marker in real_markers):
        return 0
    return None


def _discover_dfdc_metadata(root: Path) -> dict[Path, int]:
    labels: dict[Path, int] = {}
    for metadata_path in root.rglob("metadata.json"):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for filename, item in metadata.items():
            label_text = str(item.get("label", "")).upper()
            if label_text not in {"REAL", "FAKE"}:
                continue
            labels[(metadata_path.parent / filename).resolve()] = 1 if label_text == "FAKE" else 0
    return labels


def discover_videos(root: str | Path, dataset: str) -> list[VideoRecord]:
    """Discover labeled videos from common dataset folder layouts."""

    root = Path(root)
    dataset = canonical_dataset_name(dataset)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")
    dfdc_labels = _discover_dfdc_metadata(root) if dataset == DATASET_DFDC else {}
    records: list[VideoRecord] = []
    for path in sorted(_iter_video_files(root)):
        resolved = path.resolve()
        label = dfdc_labels.get(resolved)
        if label is None:
            label = _label_from_path(path, dataset)
        if label is None:
            continue
        records.append(VideoRecord(path=path, label=int(label), video_id=path.stem, dataset=dataset))
    if not records:
        raise RuntimeError(
            "No labeled videos were found. Provide a manifest CSV with path,label "
            "for custom dataset layouts."
        )
    return records


def load_manifest(path: str | Path, dataset: str) -> list[VideoRecord]:
    """Load records from a CSV with path,label[,video_id,dataset] columns."""

    manifest_path = Path(path)
    default_dataset = canonical_dataset_name(dataset)
    records: list[VideoRecord] = []
    with manifest_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not {"path", "label"}.issubset(reader.fieldnames or []):
            raise ValueError("Manifest must contain path and label columns.")
        for row in reader:
            raw_path = Path(row["path"])
            video_path = raw_path if raw_path.is_absolute() else manifest_path.parent / raw_path
            row_dataset = canonical_dataset_name(row.get("dataset") or default_dataset)
            records.append(
                VideoRecord(
                    path=video_path,
                    label=int(row["label"]),
                    video_id=row.get("video_id") or video_path.stem,
                    dataset=row_dataset,
                )
            )
    return records


def write_manifest(records: list[VideoRecord], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "label", "video_id", "dataset"])
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "path": str(record.path),
                    "label": record.label,
                    "video_id": record.video_id,
                    "dataset": record.dataset,
                }
            )


def split_records(
    records: list[VideoRecord],
    val_ratio: float = 0.1,
    seed: int = 1337,
) -> tuple[list[VideoRecord], list[VideoRecord]]:
    shuffled = records[:]
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    val_count = max(1, int(round(len(shuffled) * val_ratio)))
    return shuffled[val_count:], shuffled[:val_count]


def video_frame_count(path: str | Path, max_frames: int | None = None) -> int:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {path}")
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if count <= 0:
        return 0
    return min(count, max_frames) if max_frames is not None else count


def read_consecutive_frames(path: str | Path, start: int, num_frames: int = FRAMES) -> list[np.ndarray]:
    """Read exactly ``num_frames`` RGB frames, repeating the last if needed."""

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, start))
    frames: list[np.ndarray] = []
    while len(frames) < num_frames:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"No readable frames in video: {path}")
    while len(frames) < num_frames:
        frames.append(frames[-1].copy())
    return frames


class FrameAugmenter:
    """Video-consistent frame augmentation used only when enabled."""

    def __init__(self, config: dict | None = None) -> None:
        config = config or {}
        self.enabled = bool(config.get("enabled", False))
        self.horizontal_flip_prob = float(config.get("horizontal_flip_prob", 0.5))
        self.brightness = float(config.get("brightness", 0.0))
        self.contrast = float(config.get("contrast", 0.0))
        self.saturation = float(config.get("saturation", 0.0))

    @staticmethod
    def _adjust_saturation(frame: np.ndarray, factor: float) -> np.ndarray:
        hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * factor, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    def __call__(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        if not self.enabled:
            return frames
        out = [frame.copy() for frame in frames]
        if random.random() < self.horizontal_flip_prob:
            out = [np.ascontiguousarray(frame[:, ::-1]) for frame in out]
        brightness = 1.0 + random.uniform(-self.brightness, self.brightness)
        contrast = 1.0 + random.uniform(-self.contrast, self.contrast)
        saturation = 1.0 + random.uniform(-self.saturation, self.saturation)
        adjusted: list[np.ndarray] = []
        for frame in out:
            arr = frame.astype(np.float32)
            arr = (arr - 127.5) * contrast + 127.5
            arr = np.clip(arr * brightness, 0, 255).astype(np.uint8)
            if self.saturation > 0:
                arr = self._adjust_saturation(arr, saturation)
            adjusted.append(arr)
        return adjusted


class FaceAligner:
    """MTCNN face detection with nose-centered alignment and 300x300 crops."""

    def __init__(
        self,
        image_size: int = IMAGE_SIZE,
        margin_scale: float = 1.25,
        detect_faces: bool = True,
        device: str | torch.device | None = None,
    ) -> None:
        self.image_size = image_size
        self.margin_scale = margin_scale
        self.detect_faces = detect_faces
        self.device = str(device) if device is not None else None
        self._mtcnn = None
        self._warned_detector = False

    def _detector(self):
        if not self.detect_faces:
            return None
        if self._mtcnn is not None:
            return self._mtcnn
        try:
            from facenet_pytorch import MTCNN
        except ImportError:
            if not self._warned_detector:
                warnings.warn(
                    "facenet-pytorch is not installed; falling back to center crops.",
                    RuntimeWarning,
                )
                self._warned_detector = True
            return None
        self._mtcnn = MTCNN(keep_all=True, device=self.device)
        return self._mtcnn

    @staticmethod
    def _center_crop_box(frame: np.ndarray) -> tuple[float, float, float, float]:
        height, width = frame.shape[:2]
        side = min(height, width)
        x1 = (width - side) / 2
        y1 = (height - side) / 2
        return x1, y1, x1 + side, y1 + side

    def _detect_box(
        self,
        frame: np.ndarray,
        previous_box: tuple[float, float, float, float] | None,
    ) -> tuple[float, float, float, float]:
        detector = self._detector()
        if detector is None:
            return previous_box or self._center_crop_box(frame)
        boxes, probs, landmarks = detector.detect(frame, landmarks=True)
        if boxes is None or len(boxes) == 0:
            return previous_box or self._center_crop_box(frame)
        scores = np.asarray(probs if probs is not None else np.ones(len(boxes)), dtype=np.float32)
        best_idx = int(np.nanargmax(scores))
        box = boxes[best_idx]
        if landmarks is not None:
            nose_x, nose_y = landmarks[best_idx][2]
        else:
            nose_x = (box[0] + box[2]) / 2
            nose_y = (box[1] + box[3]) / 2
        side = self.margin_scale * max(box[2] - box[0], box[3] - box[1])
        half = side / 2
        return nose_x - half, nose_y - half, nose_x + half, nose_y + half

    @staticmethod
    def _crop_with_padding(frame: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = [int(round(value)) for value in box]
        pad_left = max(0, -x1)
        pad_top = max(0, -y1)
        pad_right = max(0, x2 - width)
        pad_bottom = max(0, y2 - height)
        if any(value > 0 for value in (pad_left, pad_top, pad_right, pad_bottom)):
            frame = cv2.copyMakeBorder(
                frame,
                pad_top,
                pad_bottom,
                pad_left,
                pad_right,
                borderType=cv2.BORDER_REFLECT_101,
            )
            x1 += pad_left
            x2 += pad_left
            y1 += pad_top
            y2 += pad_top
        crop = frame[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)]
        if crop.size == 0:
            crop = frame
        return crop

    def process(
        self,
        frames: list[np.ndarray],
        return_images: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[np.ndarray]]:
        crops: list[np.ndarray] = []
        previous_box: tuple[float, float, float, float] | None = None
        for frame in frames:
            box = self._detect_box(frame, previous_box)
            previous_box = box
            crop = self._crop_with_padding(frame, box)
            crop = cv2.resize(crop, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
            crops.append(crop)
        array = np.stack(crops).astype(np.float32) / 255.0
        mean = np.array(NORMALIZE_MEAN, dtype=np.float32).reshape(1, 1, 1, 3)
        std = np.array(NORMALIZE_STD, dtype=np.float32).reshape(1, 1, 1, 3)
        array = (array - mean) / std
        tensor = torch.from_numpy(array).permute(0, 3, 1, 2).contiguous()
        if return_images:
            return tensor, crops
        return tensor


class ClipCache:
    """File cache for aligned, normalized six-frame tensors."""

    def __init__(self, root: str | Path | None) -> None:
        self.root = Path(root) if root else None
        if self.root is not None:
            self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, record: VideoRecord, start: int, clip_len: int, image_size: int, detect_faces: bool) -> Path | None:
        if self.root is None:
            return None
        key = f"{record.path.resolve()}|{start}|{clip_len}|{image_size}|{int(detect_faces)}"
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
        return self.root / record.dataset / f"{digest}.pt"

    def load(
        self,
        record: VideoRecord,
        start: int,
        clip_len: int,
        image_size: int,
        detect_faces: bool,
    ) -> torch.Tensor | None:
        path = self._path(record, start, clip_len, image_size, detect_faces)
        if path is None or not path.exists():
            return None
        try:
            return torch.load(path, map_location="cpu")
        except (OSError, RuntimeError):
            return None

    def save(
        self,
        record: VideoRecord,
        start: int,
        clip_len: int,
        image_size: int,
        detect_faces: bool,
        tensor: torch.Tensor,
    ) -> None:
        path = self._path(record, start, clip_len, image_size, detect_faces)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(tensor.cpu(), path)


class ISTVTVideoDataset(Dataset):
    """Sample or enumerate six consecutive aligned face crops from videos."""

    def __init__(
        self,
        records: list[VideoRecord],
        clip_len: int = FRAMES,
        image_size: int = IMAGE_SIZE,
        training: bool = True,
        enumerate_clips: bool = False,
        clip_stride: int = FRAMES,
        detect_faces: bool = True,
        device: str | torch.device | None = None,
        seed: int = 1337,
        cache_dir: str | Path | None = None,
        augmentation: dict | None = None,
        max_clips_per_video: int | None = None,
    ) -> None:
        self.records = records
        self.clip_len = clip_len
        self.image_size = image_size
        self.training = training
        self.enumerate_clips = enumerate_clips
        self.clip_stride = max(1, clip_stride)
        self.detect_faces = detect_faces
        self.rng = random.Random(seed)
        self.aligner = FaceAligner(image_size=image_size, detect_faces=detect_faces, device=device)
        self.augmenter = FrameAugmenter(augmentation)
        self.cache = ClipCache(cache_dir)
        self.max_clips_per_video = max_clips_per_video
        self.clip_index = self._build_clip_index() if enumerate_clips else []

    def _max_frames_for_record(self, record: VideoRecord) -> int | None:
        if record.dataset == DATASET_FACEFORENSICS:
            return 270
        return None

    def _build_clip_index(self) -> list[tuple[int, int]]:
        clip_index: list[tuple[int, int]] = []
        for record_idx, record in enumerate(self.records):
            try:
                count = video_frame_count(record.path, max_frames=self._max_frames_for_record(record))
            except RuntimeError:
                continue
            max_start = max(0, count - self.clip_len)
            starts = list(range(0, max_start + 1, self.clip_stride)) or [0]
            if self.max_clips_per_video and len(starts) > self.max_clips_per_video:
                indices = np.linspace(0, len(starts) - 1, self.max_clips_per_video).round().astype(int)
                starts = [starts[index] for index in sorted(set(indices.tolist()))]
            clip_index.extend((record_idx, start) for start in starts)
        return clip_index

    def __len__(self) -> int:
        return len(self.clip_index) if self.enumerate_clips else len(self.records)

    def _sample_start(self, record: VideoRecord) -> int:
        count = video_frame_count(record.path, max_frames=self._max_frames_for_record(record))
        max_start = max(0, count - self.clip_len)
        if self.training and max_start > 0:
            return self.rng.randint(0, max_start)
        return max_start // 2

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        if self.enumerate_clips:
            record_idx, start = self.clip_index[index]
            record = self.records[record_idx]
        else:
            record = self.records[index]
            start = self._sample_start(record)

        video_tensor = None
        if not (self.training and self.augmenter.enabled):
            video_tensor = self.cache.load(record, start, self.clip_len, self.image_size, self.detect_faces)
        if video_tensor is None:
            frames = read_consecutive_frames(record.path, start=start, num_frames=self.clip_len)
            frames = self.augmenter(frames) if self.training else frames
            video_tensor = self.aligner.process(frames)
            if not (self.training and self.augmenter.enabled):
                self.cache.save(record, start, self.clip_len, self.image_size, self.detect_faces, video_tensor)

        return {
            "video": video_tensor,
            "label": torch.tensor(float(record.label), dtype=torch.float32),
            "video_id": record.video_id,
            "path": str(record.path),
            "start": torch.tensor(start, dtype=torch.long),
            "clip_len": torch.tensor(self.clip_len, dtype=torch.long),
        }


def make_records(dataset: str, data_root: str | None = None, manifest: str | None = None) -> list[VideoRecord]:
    if manifest:
        return load_manifest(manifest, dataset)
    if not data_root:
        raise ValueError("Either data_root or manifest must be provided.")
    return discover_videos(data_root, dataset)
