"""Tests of the per-operation memory tracer (neural_lam/op_memory.py), CPU"""

# Third-party
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pytorch_lightning")

# Local
from neural_lam.op_memory import OpMemoryMode  # noqa: E402


def test_records_every_operation_and_names_each_once():
    counter = iter(range(10**6))
    mode = OpMemoryMode(
        memory_fn=lambda: next(counter) * 100, backward_fn=lambda: False
    )
    with mode:
        x = torch.ones(4)
        y = (x * 2 + 1) * 3
    del y
    assert len(mode.allocated) == len(mode.op_ids) >= 4
    assert mode.allocated == sorted(mode.allocated)  # the fake only grows
    assert len(mode.names) == len(set(mode.names))
    assert any("mul" in name for name in mode.names)
    assert mode.backward_start is None


def test_backward_operations_are_recognised():
    """Needs the dispatch mode to reach the autograd engine"""
    weight = torch.ones(4, requires_grad=True)
    mode = OpMemoryMode(memory_fn=lambda: 0)
    with mode:
        loss = (weight * 2).sum()
        before = len(mode.allocated)
        loss.backward()
    assert mode.backward_start is not None
    assert mode.backward_start >= before  # forward ops come first
    assert len(mode.allocated) > before


def test_result_is_unchanged_by_tracing():
    weight = torch.arange(4.0, requires_grad=True)
    expected = (weight**2).sum()
    expected.backward()
    plain = weight.grad.clone()
    weight.grad = None
    with OpMemoryMode(memory_fn=lambda: 0):
        loss = (weight**2).sum()
        loss.backward()
    assert torch.equal(weight.grad, plain)
