"""The halo cache of checkpointed steps (graph_parallel.record_and_replay_halos).

Single process, no process group: ``_exchange`` is replaced by a fake that
fills the receive buffers with a call counter, so every real exchange gives
different values. With the cache, the recomputation must reuse the values of
the forward pass and run no forward exchange, backward must still run every
adjoint exchange, and the gradients must equal those without checkpointing.
The multi-rank equality checks are in test_graph_parallel_owner_valid.py.
"""

# Third-party
import pytest
import torch
import torch.utils.checkpoint

# First-party
from neural_lam import graph_parallel as gp


class _FakeExchange:
    """Stands in for ``_exchange``: counts forward and backward calls and
    fills forward receives with 1, 2, 3, ... per call."""

    def __init__(self):
        self.forward = 0
        self.backward = 0

    def __call__(self, sends, receives, peers, group, tag):
        if tag % 2 == 0:
            self.forward += 1
            for value in receives:
                value.fill_(float(self.forward))
        else:
            self.backward += 1
            for value in receives:
                value.zero_()


@pytest.fixture
def fake(monkeypatch):
    exchange = _FakeExchange()
    monkeypatch.setattr(gp, "_exchange", exchange)
    return exchange


def _exchange(owned):
    """One halo exchange with one fake peer: 2 rows sent, 3 halo rows."""
    send = torch.tensor([0, 1])
    recv = torch.tensor([0, 1, 2])
    return gp._HaloExchange.apply(owned, (send,), (recv,), 3, (1,), None, 0)


def _step(weight):
    def run(owned):
        # Two exchanges per step; the received rows of the first (rows 4:)
        # enter the second, so the gradients depend on the halo values.
        first = _exchange(owned * weight)
        second = _exchange((first[:4] + first[4:].sum(0)).tanh() * weight)
        return (second**2).sum()

    return run


def _gradients(weight, owned, checkpoint, cache):
    weight = weight.detach().clone().requires_grad_()
    owned = owned.detach().clone().requires_grad_()
    step = _step(weight)
    if cache:
        step = gp.record_and_replay_halos(step)
    if checkpoint:
        loss = torch.utils.checkpoint.checkpoint(step, owned, use_reentrant=False)
    else:
        loss = step(owned)
    loss.backward()
    return loss.detach(), weight.grad, owned.grad


def _inputs():
    generator = torch.Generator().manual_seed(7)
    weight = torch.rand(4, 3, generator=generator, dtype=torch.float64)
    owned = torch.rand(4, 3, generator=generator, dtype=torch.float64)
    return weight, owned


def test_recomputation_replays_the_forward_halos(fake):
    weight, owned = _inputs()
    expected = _gradients(weight, owned, checkpoint=False, cache=False)
    assert (fake.forward, fake.backward) == (2, 2)

    fake.forward = fake.backward = 0
    # Without the cache, the recomputation exchanges again and here receives
    # different values (the fake counts on), so the gradients change: the
    # cache is what makes a recomputation see the forward pass's halos.
    uncached = _gradients(weight, owned, checkpoint=True, cache=False)
    assert (fake.forward, fake.backward) == (4, 2)
    assert not torch.equal(uncached[1], expected[1])

    fake.forward = fake.backward = 0
    cached = _gradients(weight, owned, checkpoint=True, cache=True)
    assert (fake.forward, fake.backward) == (2, 2)
    for actual, wanted in zip(cached, expected):
        assert torch.equal(actual, wanted)
    assert gp._ACTIVE_HALO_CACHE is None


def test_without_checkpoint_the_cache_changes_nothing(fake):
    weight, owned = _inputs()
    expected = _gradients(weight, owned, checkpoint=False, cache=False)
    fake.forward = fake.backward = 0
    actual = _gradients(weight, owned, checkpoint=False, cache=True)
    assert (fake.forward, fake.backward) == (2, 2)
    for left, right in zip(actual, expected):
        assert torch.equal(left, right)


def test_second_backward_exchanges_again(fake):
    """retain_graph: the first recomputation spends the cache, the second
    communicates as without it."""
    weight, owned = _inputs()
    weight.requires_grad_()
    step = gp.record_and_replay_halos(_step(weight))
    loss = torch.utils.checkpoint.checkpoint(step, owned, use_reentrant=False)
    loss.backward(retain_graph=True)
    assert (fake.forward, fake.backward) == (2, 2)
    loss.backward()
    assert (fake.forward, fake.backward) == (4, 4)


def test_replay_rejects_a_different_exchange():
    cache = gp._HaloCache()
    cache.store(torch.zeros(2, 3, dtype=torch.float64))
    cache.state = "replay"
    with pytest.raises(RuntimeError, match="expects"):
        cache.take([2, 4], torch.float64, torch.device("cpu"))
    cache.position = 0
    cache.take([2, 3], torch.float64, torch.device("cpu"))
    assert cache.halos == [None]  # released once replayed
    with pytest.raises(RuntimeError, match="more halo exchanges"):
        cache.take([2, 3], torch.float64, torch.device("cpu"))
    cache.position = 0
    with pytest.raises(RuntimeError, match="already replayed"):
        cache.take([2, 3], torch.float64, torch.device("cpu"))


def test_model_without_graph_parallel_ignores_the_flag():
    """unroll_ckpt_func only wraps when install_graph_parallel set the
    wrapper; the flag alone changes nothing."""
    from neural_lam.models.ar_model import ARModel

    class Holder(torch.nn.Module):
        unroll_ckpt_func = ARModel.unroll_ckpt_func
        step_checkpoint_active = ARModel.step_checkpoint_active
        run_step_block = ARModel.run_step_block

    holder = Holder().train()
    holder.grad_checkpointing = True
    holder.halo_cache = True
    calls = []
    leaf = torch.ones(2, requires_grad=True)
    # x.sin() saves its input, so backward recomputes the step.
    out = holder.unroll_ckpt_func(lambda x: calls.append(1) or x.sin(), leaf)
    out.sum().backward()
    assert len(calls) == 2  # forward and recomputation, no wrapper involved
    holder.halo_cache_wrapper = lambda func: (calls.append("wrapped"), func)[1]
    holder.unroll_ckpt_func(lambda x: x.sin(), leaf)
    assert "wrapped" in calls
    holder.halo_cache = False
    calls.clear()
    holder.unroll_ckpt_func(lambda x: x.sin(), leaf)
    assert "wrapped" not in calls



def test_on_by_default_with_an_off_switch():
    """--halo_cache is on unless --no-halo_cache is given (decided after
    jobs 111705 and 111731: 2 to 5 % faster at 0.25 degree, same memory)."""
    from neural_lam.train_model import build_parser

    parser = build_parser()
    assert parser.parse_args([]).halo_cache is True
    assert parser.parse_args(["--halo_cache"]).halo_cache is True
    assert parser.parse_args(["--no-halo_cache"]).halo_cache is False
