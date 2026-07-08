"""Command-line helpers shared by ISTVT scripts."""

from __future__ import annotations

import argparse
from typing import Any

from .config import load_config, parse_key_value_overrides


def add_config_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=None, help="YAML config path.")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Override a config value, for example training.batch_size=8.",
    )


def put_override(root: dict[str, Any], dotted_path: str, value: Any) -> None:
    cursor = root
    parts = dotted_path.split(".")
    for part in parts[:-1]:
        cursor = cursor.setdefault(part, {})
    cursor[parts[-1]] = value


def config_from_args(args: argparse.Namespace, mappings: dict[str, str]) -> dict[str, Any]:
    overrides = parse_key_value_overrides(getattr(args, "override", []))
    for attr, dotted_path in mappings.items():
        value = getattr(args, attr, None)
        if value is not None:
            put_override(overrides, dotted_path, value)
    return load_config(getattr(args, "config", None), overrides=overrides)
