"""Config loading and CLI override handling.

The regression pinned here caused four CDC-theta values to produce byte-identical
results during development. With argparse ``nargs="*"``, a second ``--set`` flag
*replaces* the first rather than extending it, so ``run_ablations.sh`` -- which appends
its own ``--set $EXTRA`` -- silently discarded every override the ablation had set.
Nothing errored. The sweep simply reported that theta does not matter, which would have
gone into the README as a finding.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest
import yaml

from src.utils import add_override_argument, deep_update, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    add_override_argument(parser)
    return parser


# --------------------------------------------------------------------------------------
# The regression
# --------------------------------------------------------------------------------------
def test_repeated_set_flags_accumulate():
    """THE bug. A wrapper script appending its own --set must not erase the caller's."""
    args = _parser().parse_args(
        [
            "--set", "seed=1337", "model.spatial.cdc_theta=0.0",
            "--set", "paths.manifest=data/other.csv", "optim.epochs=1",
        ]
    )
    assert args.overrides == [
        "seed=1337",
        "model.spatial.cdc_theta=0.0",
        "paths.manifest=data/other.csv",
        "optim.epochs=1",
    ]


def test_overrides_from_both_set_flags_reach_the_config():
    """End to end: the value from the FIRST --set must survive into the loaded config."""
    args = _parser().parse_args(
        [
            "--set", "model.spatial.cdc_theta=0.0",
            "--set", "optim.epochs=1",
        ]
    )
    cfg = load_config(REPO_ROOT / "configs" / "protocol_p1.yaml", args.overrides)
    assert cfg["model"]["spatial"]["cdc_theta"] == 0.0  # not the 0.7 default
    assert cfg["optim"]["epochs"] == 1


def test_single_set_flag_still_works():
    args = _parser().parse_args(["--set", "seed=7"])
    assert args.overrides == ["seed=7"]
    assert _parser().parse_args([]).overrides == []


def test_every_cli_uses_the_shared_helper():
    """A module that hand-rolls its own --set would silently reintroduce the bug."""
    import inspect

    from src import evaluate, export, interpret, train
    from src.data import build_splits, source_probe

    for module in (train, evaluate, interpret, export, build_splits, source_probe):
        source = inspect.getsource(module)
        assert "add_override_argument(parser)" in source, module.__name__
        assert 'dest="overrides"' not in source, (
            f"{module.__name__} hand-rolls --set instead of using the shared helper"
        )


# --------------------------------------------------------------------------------------
# Config loading
# --------------------------------------------------------------------------------------
def test_base_inheritance_merges_deeply():
    cfg = load_config(REPO_ROOT / "configs" / "protocol_p3.yaml")
    assert cfg["protocol"] == "p3_a"          # from the protocol file
    assert cfg["data"]["image_size"] == 224    # inherited from base
    assert cfg["model"]["frequency"]["drop_ll"] is True


def test_override_values_are_parsed_as_yaml_not_strings():
    cfg = load_config(
        REPO_ROOT / "configs" / "protocol_p1.yaml",
        [
            "loss.aux_lambda=0.0",
            "model.frequency.drop_ll=false",
            "data.eval_jpeg_quality=null",
            "model.frequency.stem_widths=[8,16]",
            "model.variant=freq_only",
        ],
    )
    assert cfg["loss"]["aux_lambda"] == 0.0 and isinstance(cfg["loss"]["aux_lambda"], float)
    assert cfg["model"]["frequency"]["drop_ll"] is False
    assert cfg["data"]["eval_jpeg_quality"] is None
    assert cfg["model"]["frequency"]["stem_widths"] == [8, 16]
    assert cfg["model"]["variant"] == "freq_only"


def test_override_can_create_a_missing_nested_key():
    cfg = load_config(REPO_ROOT / "configs" / "protocol_p1.yaml", ["model.arch=efficientnet_b0"])
    assert cfg["model"]["arch"] == "efficientnet_b0"


def test_malformed_override_is_rejected():
    with pytest.raises(ValueError, match="a.b.c=value"):
        load_config(REPO_ROOT / "configs" / "protocol_p1.yaml", ["seed 1337"])


def test_deep_update_does_not_mutate_its_input():
    base = {"a": {"b": 1, "c": 2}}
    merged = deep_update(base, {"a": {"b": 99}})
    assert merged["a"] == {"b": 99, "c": 2}
    assert base["a"]["b"] == 1


@pytest.mark.parametrize(
    "name", ["base.yaml", "protocol_p1.yaml", "protocol_p2.yaml", "protocol_p3.yaml"]
)
def test_shipped_configs_are_valid_yaml_and_load(name):
    path = REPO_ROOT / "configs" / name
    assert yaml.safe_load(path.read_text(encoding="utf-8")) is not None
    cfg = load_config(path)
    for key in ("seed", "paths", "data", "model", "loss", "optim", "eval"):
        assert key in cfg, f"{name} is missing '{key}'"
