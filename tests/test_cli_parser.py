"""Exercise the actual parser without importing GPU/model dependencies."""
import argparse
import ast
from pathlib import Path

import pytest


def parser():
    path = Path(__file__).resolve().parents[1] / "src/peft_probe/cli.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_parser"
    )
    scope = {"argparse": argparse}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), scope)
    return scope["_parser"]()


@pytest.mark.parametrize("adapter", ["a", "b"])
def test_training_adapter_option_is_not_a_global_abbreviation(adapter):
    args = parser().parse_args([
        "--config", "configs/pilot_llama2_retrain.yaml",
        "train-adapter", "--adapter", adapter,
    ])
    assert args.adapter == adapter
    assert args.command == "train-adapter"
    assert args.config == "configs/pilot_llama2_retrain.yaml"


def test_full_global_adapter_option_remains_supported():
    args = parser().parse_args([
        "--adapter-invariant-config", "custom.yaml", "analyze-adapter-invariant",
    ])
    assert args.adapter_invariant_config == "custom.yaml"


def test_missing_adapter_is_rejected():
    with pytest.raises(SystemExit) as error:
        parser().parse_args(["train-adapter"])
    assert error.value.code == 2
