"""The --matmul_precision option of train_model: default high, as upstream,
and passed to torch."""

# Standard library
import ast
from pathlib import Path

# Third-party
import pytest
import torch

SOURCE = Path(__file__).resolve().parents[1] / "neural_lam" / "train_model.py"


def precision_arguments():
    """Source of every value passed to set_float32_matmul_precision."""
    return [
        ast.unparse(node.args[0])
        for node in ast.walk(ast.parse(SOURCE.read_text()))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "set_float32_matmul_precision"
    ]


def test_the_precision_comes_from_the_option():
    assert precision_arguments() == ["args.matmul_precision"]


def test_parser_default_is_high_and_highest_can_be_chosen():
    pytest.importorskip("pytorch_lightning")
    # First-party
    from neural_lam.train_model import build_parser

    assert build_parser().parse_args([]).matmul_precision == "high"
    chosen = build_parser().parse_args(["--matmul_precision", "highest"])
    assert chosen.matmul_precision == "highest"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--matmul_precision", "exact"])


def test_torch_takes_every_choice():
    before = torch.get_float32_matmul_precision()
    try:
        for choice in ("highest", "high", "medium"):
            torch.set_float32_matmul_precision(choice)
            assert torch.get_float32_matmul_precision() == choice
    finally:
        torch.set_float32_matmul_precision(before)
