"""
Tests of the latent-split checkpoint policies (--ckpt_policy latent and
latent+internal).

The policy logic needs no data. The model tests build a small GraphEFM from
the 1 degree config (like tests/test_graph_crps_stochasticity.py, slow on
CPU) and check that cutting a forecast step into two checkpointed blocks gives
the same loss terms, predictions and parameter gradients as the uncut step,
including the latent noise, and that exactly the expected blocks run.
"""

# Standard library
from pathlib import Path

# Third-party
import pytest
import torch
from torch import nn

# First-party
from neural_lam import checkpointing
from neural_lam.models.ar_model import ARModel

LATENT = ("latent", "latent+internal")
needs_data = pytest.mark.skipif(
    not Path("data/global_ocean_1_density.yaml").exists(),
    reason="needs the 1 degree data of the training scripts",
)


@pytest.mark.parametrize(
    "policy, expected",
    [
        ("latent", (True, False)),
        ("latent+internal", (True, True)),
    ],
)
def test_latent_policy_flags(policy, expected):
    # Step-level on, even for a single step, like "unroll"
    assert checkpointing.policy_flags(policy) == expected
    assert checkpointing.uses_latent_split(policy)
    assert policy in checkpointing.CKPT_POLICIES


@pytest.mark.parametrize(
    "policy",
    [p for p in checkpointing.CKPT_POLICIES if p not in LATENT],
)
def test_other_policies_do_not_cut_at_the_latent(policy):
    assert not checkpointing.uses_latent_split(policy)


class _Stub(nn.Module):
    update_checkpointing = ARModel.update_checkpointing
    _policy_in_use = ARModel._policy_in_use

    def __init__(self, policy, supports):
        super().__init__()
        self.ckpt_policy = policy
        self.args = type("Args", (), {"grad_checkpointing": False})()
        self.supports_latent_split = supports
        self.grad_checkpointing = None


def test_unsupported_model_rejects_latent_policies():
    for policy in LATENT:
        with pytest.raises(ValueError, match="latent"):
            _Stub(policy, supports=False).update_checkpointing(1)
    stub = _Stub("latent", supports=True)
    stub.update_checkpointing(1)
    assert stub.grad_checkpointing is True and stub.ckpt_latent is True
    # "auto" before a policy is chosen: the smallest one the model supports
    stub = _Stub("auto", supports=True)
    stub.update_checkpointing(1)
    assert stub.ckpt_latent is True
    stub = _Stub("unroll", supports=False)  # other policies unaffected
    stub.update_checkpointing(1)
    assert stub.grad_checkpointing is True and stub.ckpt_latent is False


# ----------------------------------------------------------------- model
def _efm(policy, steps_k=-1):
    # Imported here: building the model needs the data of the 1 degree config
    from tests import test_graph_crps_stochasticity as base

    torch.manual_seed(1)
    model = base._make("graph_efm", ["--ckpt_policy", policy])
    model.ckpt_unroll_steps = steps_k
    model.update_checkpointing(2)
    return model


def _step_inputs():
    from tests import test_graph_crps_stochasticity as base

    _, _, batch = base._setup()
    init, target, forcing, boundary, atmosphere, _ = batch
    prev_states = init  # (B, 2, N, d), input_steps = 2
    return (
        prev_states,
        target[:, 0],
        forcing[:, 0],
        None if boundary is None else boundary[:, 0],
        atmosphere[:, 0],
    )


def _run(model, func_name, inputs, seed=7):
    model.train()
    model.zero_grad()
    checkpointing.reset_counts()
    torch.manual_seed(seed)
    like, kl, mean, std = getattr(model, func_name)(*inputs)
    loss = -like.mean() + (0.0 if kl is None else kl.mean())
    loss = loss + (mean**2).mean()
    loss.backward()
    grads = {
        name: p.grad.clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }
    return (like, kl, mean, std), grads, checkpointing.get_counts()


@pytest.mark.parametrize("policy", LATENT)
@needs_data
def test_latent_split_matches_uncut_step(policy):
    """Same values, same latent noise, same gradients as compute_step_loss"""
    model = _efm(policy)
    inputs = _step_inputs()
    ref_out, ref_grads, _ = _run(model, "compute_step_loss", inputs)
    out, grads, counts = _run(model, "compute_step_loss_latent_split", inputs)
    for a, b in zip(ref_out, out):
        if a is not None:
            assert torch.allclose(a, b, rtol=1e-4, atol=1e-6)
    # Per tensor, not per entry: the split embeds the previous state in a second
    # block, so float32 gradients add up in another order. Entries far below
    # the size of their tensor differ by more than a fixed tolerance then (the
    # two paths agree to 1e-14 in float64).
    assert grads.keys() == ref_grads.keys()
    for name, ref in ref_grads.items():
        error = (grads[name] - ref).norm() / ref.norm().clamp_min(1e-12)
        assert error < 1e-4, f"{name}: relative error {error}"
    # Two step-level blocks per step: encoder and decoder
    assert counts["unroll_blocks"] == 2


@needs_data
def test_latent_cut_does_not_change_the_uncut_step():
    """compute_step_loss itself is the plain step with no blocks"""
    model = _efm("latent")
    _, _, counts = _run(model, "compute_step_loss", _step_inputs())
    assert counts["unroll_blocks"] == 0


@needs_data
def test_latent_recomputes_layers_like_unroll():
    """Layer executions of one step: latent 2N, latent+internal 3N"""
    inputs = _step_inputs()
    calls = {}
    for policy in ("off", "latent", "latent+internal", "unroll"):
        model = _efm(policy)
        func = (
            "compute_step_loss_latent_split"
            if policy.startswith("latent")
            else "compute_step_loss"
        )
        if policy == "unroll":
            model.train()
            checkpointing.reset_counts()
            torch.manual_seed(7)
            model.unroll_ckpt_func(model.compute_step_loss, *inputs, step=0)[
                0
            ].sum().backward()
            calls[policy] = checkpointing.get_counts()["layer_calls"]
        else:
            calls[policy] = _run(model, func, inputs)[2]["layer_calls"]
    # The cut adds embedders only; GNN layers run exactly as often as with
    # the corresponding step-level policy
    assert calls["latent"] == calls["unroll"] == 2 * calls["off"]
    assert calls["latent+internal"] == 3 * calls["off"]


@needs_data
def test_training_step_uses_the_cut_only_when_checkpointed():
    """Steps beyond --ckpt_unroll_steps run uncut, others as two blocks"""
    model = _efm("latent", steps_k=1)
    model.train()
    assert model.step_checkpoint_active(0)
    assert not model.step_checkpoint_active(1)
    model.eval()
    assert not model.step_checkpoint_active(0)
    with torch.no_grad():
        model.train()
        assert not model.step_checkpoint_active(0)
