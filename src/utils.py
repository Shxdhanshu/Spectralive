"""Shared plumbing: seeding, config loading, result logging.

Everything in SPECTRALIVE is config-driven and seeded. Splits must be byte-identical
across runs, and every result row carries the seed that produced it.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
import yaml

# Repository root: this file is <root>/src/utils.py
REPO_ROOT = Path(__file__).resolve().parent.parent

LOGGER_NAME = "spectralive"

# Windows consoles default to cp1252, and torch's ONNX exporter prints U+2705 status
# ticks. Piping any script through a shell then dies with UnicodeEncodeError deep inside
# a third-party progress printer. Force UTF-8 on the standard streams at import.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):  # already redirected, or not a TextIO
        pass


# --------------------------------------------------------------------------------------
# Seeding
# --------------------------------------------------------------------------------------
def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed every RNG the pipeline touches.

    Args:
        seed: The seed.
        deterministic: If True, force cuDNN into deterministic mode. Slower, but
            required for the "splits must be byte-identical across runs" guarantee
            and for reproducible ablations.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """DataLoader worker init function; keeps augmentation RNG reproducible."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------
def deep_update(base: dict, override: Mapping) -> dict:
    """Recursively merge ``override`` into ``base``, returning a new dict."""
    out = dict(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, Mapping):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path, overrides: Sequence[str] | None = None) -> dict:
    """Load a YAML config, resolving a single ``_base_`` inheritance level chain.

    Args:
        path: Path to the YAML file.
        overrides: CLI overrides of the form ``a.b.c=value``. Values are parsed with
            ``yaml.safe_load``, so ``0.7``, ``true``, ``null`` and ``[1,2]`` all work.

    Returns:
        The merged config dict.
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    base_name = cfg.pop("_base_", None)
    if base_name is not None:
        base_cfg = load_config(path.parent / base_name)
        cfg = deep_update(base_cfg, cfg)

    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like a.b.c=value, got: {item!r}")
        dotted, raw = item.split("=", 1)
        value = yaml.safe_load(raw)
        node = cfg
        keys = dotted.split(".")
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = value
    return cfg


def add_override_argument(parser) -> None:
    """Add the standard ``--set a.b.c=value`` argument to a CLI parser.

    ``action="extend"`` is load-bearing, not stylistic. With plain ``nargs="*"`` a
    second ``--set`` flag REPLACES the first instead of adding to it. Wrapper scripts
    routinely append their own ``--set $EXTRA``, which would then silently discard every
    override the caller passed. That failure is invisible -- it shows up as a parameter
    sweep returning suspiciously identical rows, not as an error -- and it did exactly
    that here before being caught. See tests/test_config.py.
    """
    parser.add_argument(
        "--set",
        dest="overrides",
        nargs="*",
        action="extend",
        default=[],
        metavar="KEY=VALUE",
        help="Config overrides, e.g. --set model.variant=both seed=42. "
        "Repeatable; every occurrence accumulates.",
    )


def resolve_path(cfg: dict, key: str) -> Path:
    """Resolve ``cfg['paths'][key]`` against the repo root if it is relative."""
    raw = Path(cfg["paths"][key])
    return raw if raw.is_absolute() else (REPO_ROOT / raw)


def save_config(cfg: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)


# --------------------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------------------
def get_logger(name: str = LOGGER_NAME) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        # stdout, not stderr: these are progress messages, not failures, and shells
        # that treat stderr as an error signal otherwise flag every INFO line.
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


# --------------------------------------------------------------------------------------
# Result CSVs
# --------------------------------------------------------------------------------------
def append_result_row(csv_path: str | Path, row: Mapping[str, Any]) -> None:
    """Append one result row, widening the header if new columns appear.

    Result CSVs accumulate across runs (protocols, variants, seeds). Rewriting the
    whole file on a header change keeps them readable by pandas without surprises.
    """
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    row = {k: _csv_scalar(v) for k, v in row.items()}

    existing: list[dict] = []
    fieldnames: list[str] = []
    if csv_path.exists() and csv_path.stat().st_size > 0:
        with open(csv_path, "r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            fieldnames = list(reader.fieldnames or [])
            existing = list(reader)

    for key in row:
        if key not in fieldnames:
            fieldnames.append(key)

    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for old in existing:
            writer.writerow({k: old.get(k, "") for k in fieldnames})
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def _csv_scalar(value: Any) -> Any:
    """Flatten lists/dicts to JSON so they survive a CSV round-trip."""
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value)
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def write_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, default=str)


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------------------
# Torch helpers
# --------------------------------------------------------------------------------------
def get_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def count_parameters(model: torch.nn.Module, trainable_only: bool = True) -> int:
    params: Iterable[torch.nn.Parameter] = model.parameters()
    if trainable_only:
        params = (p for p in params if p.requires_grad)
    return sum(p.numel() for p in params)


def file_size_mb(path: str | Path) -> float:
    return Path(path).stat().st_size / (1024 * 1024)
