"""The --deterministic option of train_model: default on, and passed to the
trainer."""

# Standard library
import ast
from pathlib import Path

# Third-party
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "neural_lam" / "train_model.py"


def trainer_keyword():
    """Source of the value train_model passes as pl.Trainer(deterministic=)."""
    found = []
    for node in ast.walk(ast.parse(SOURCE.read_text())):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "Trainer"
        ):
            found += [
                ast.unparse(keyword.value)
                for keyword in node.keywords
                if keyword.arg == "deterministic"
            ]
    return found


def test_every_trainer_takes_the_mode_from_the_option():
    values = trainer_keyword()
    assert values == ["args.deterministic == 'on'"]


def test_parser_default_is_on_and_off_can_be_chosen():
    pytest.importorskip("pytorch_lightning")
    # First-party
    from neural_lam.train_model import build_parser

    assert build_parser().parse_args([]).deterministic == "on"
    chosen = build_parser().parse_args(["--deterministic", "off"])
    assert chosen.deterministic == "off"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--deterministic", "sometimes"])


def test_lightning_switches_the_algorithms_with_the_trainer_argument():
    pl = pytest.importorskip("pytorch_lightning")
    # Third-party
    import torch

    before = torch.are_deterministic_algorithms_enabled()
    try:
        for mode, expected in (("on", True), ("off", False)):
            pl.Trainer(
                deterministic=mode == "on",
                accelerator="cpu",
                logger=False,
                enable_checkpointing=False,
                enable_progress_bar=False,
            )
            assert torch.are_deterministic_algorithms_enabled() is expected
    finally:
        torch.use_deterministic_algorithms(before)
