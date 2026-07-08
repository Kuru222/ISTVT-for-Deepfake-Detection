"""Evaluate one ISTVT checkpoint across multiple target datasets."""

from __future__ import annotations

import argparse
import copy
import csv
import sys
from pathlib import Path
from typing import Iterable

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import build_dataset, build_eval_records, build_loader, build_model, evaluate
from evaluation import save_evaluation_artifacts
from losses import build_bce_loss
from utils import get_device, load_checkpoint, load_config, parse_key_value_overrides, save_config, save_json, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cross-dataset evaluation for an ISTVT checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to a trained ISTVT checkpoint.")
    parser.add_argument(
        "--target",
        action="append",
        default=[],
        metavar="DATASET=ROOT",
        help="Dataset name and root directory, for example celebdf=D:/datasets/Celeb-DF.",
    )
    parser.add_argument(
        "--manifest-target",
        action="append",
        default=[],
        metavar="DATASET=CSV",
        help="Dataset name and manifest CSV, for example dfdc=D:/splits/dfdc_test.csv.",
    )
    parser.add_argument("--config", default=None, help="Base YAML config path.")
    parser.add_argument("--output-root", default="test_outputs/cross_dataset")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--clip-stride", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-face-detection", action="store_true")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Override a config value, for example model.store_attention=false.",
    )
    return parser.parse_args()


def _parse_specs(items: Iterable[str], kind: str) -> list[tuple[str, str]]:
    specs: list[tuple[str, str]] = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"{kind} must be formatted as DATASET=PATH: {item}")
        dataset, path = item.split("=", 1)
        dataset = dataset.strip()
        path = path.strip()
        if not dataset or not path:
            raise ValueError(f"{kind} must include both dataset and path: {item}")
        specs.append((dataset, path))
    return specs


def _target_config(base_config: dict, dataset: str, path: str, is_manifest: bool, output_dir: Path) -> dict:
    config = copy.deepcopy(base_config)
    config["data"]["dataset"] = dataset
    config["data"]["data_root"] = None if is_manifest else path
    config["data"]["manifest"] = None
    config["data"]["test_manifest"] = path if is_manifest else None
    config["evaluation"]["output_dir"] = str(output_dir)
    return config


@torch.no_grad()
def main() -> None:
    args = parse_args()
    root_targets = _parse_specs(args.target, "--target")
    manifest_targets = _parse_specs(args.manifest_target, "--manifest-target")
    if not root_targets and not manifest_targets:
        raise ValueError("Provide at least one --target or --manifest-target.")

    overrides = parse_key_value_overrides(args.override)
    if args.batch_size is not None:
        overrides.setdefault("evaluation", {})["batch_size"] = args.batch_size
    if args.num_workers is not None:
        overrides.setdefault("evaluation", {})["num_workers"] = args.num_workers
    if args.clip_stride is not None:
        overrides.setdefault("data", {})["clip_stride"] = args.clip_stride
    if args.no_amp:
        overrides.setdefault("evaluation", {})["amp"] = False
    if args.no_face_detection:
        overrides.setdefault("data", {})["detect_faces"] = False

    base_config = load_config(args.config, overrides=overrides)
    set_seed(int(base_config.get("seed", 1337)), deterministic=bool(base_config.get("deterministic", True)))
    device = get_device(args.device)
    model = build_model(base_config, device=device, data_parallel=False)
    load_checkpoint(model, args.checkpoint, strict=True)
    criterion = build_bce_loss()
    use_amp = device.type == "cuda" and bool(base_config["evaluation"].get("amp", True))

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, str | float]] = []

    targets = [(dataset, path, False) for dataset, path in root_targets]
    targets.extend((dataset, path, True) for dataset, path in manifest_targets)
    for dataset, path, is_manifest in targets:
        target_output = output_root / dataset
        config = _target_config(base_config, dataset, path, is_manifest=is_manifest, output_dir=target_output)
        records = build_eval_records(config)
        dataset_obj = build_dataset(
            records,
            config,
            training=False,
            enumerate_clips=True,
            device=device if device.type == "cuda" else None,
        )
        loader = build_loader(
            dataset_obj,
            batch_size=int(config["evaluation"]["batch_size"]),
            num_workers=config["evaluation"].get("num_workers"),
            device=device,
            shuffle=False,
        )
        result = evaluate(
            model,
            loader,
            criterion,
            device=device,
            use_amp=use_amp,
            threshold=float(config["evaluation"].get("threshold", 0.5)),
            description=f"test {dataset}",
        )
        metrics = save_evaluation_artifacts(
            result.clip_rows,
            target_output,
            threshold=float(config["evaluation"].get("threshold", 0.5)),
        )
        save_config(config, target_output / "config.yaml")
        row: dict[str, str | float] = {"dataset": dataset, "source": path}
        row.update({f"video_{key}": value for key, value in metrics["video"].items()})
        summary_rows.append(row)
        print(
            f"{dataset}: "
            f"accuracy={metrics['video']['accuracy']:.6f} "
            f"auroc={metrics['video']['auroc']:.6f} "
            f"f1={metrics['video']['f1']:.6f}"
        )

    save_json({"targets": summary_rows}, output_root / "summary.json")
    if summary_rows:
        with (output_root / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)


if __name__ == "__main__":
    main()
