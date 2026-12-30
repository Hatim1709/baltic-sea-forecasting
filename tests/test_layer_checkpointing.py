"""Per-layer gradient checkpointing of the graph layers.

The layer outputs and all gradients (inputs and parameters) must be bit for
bit the same with and without the layer's ``ckpt_inner`` switch (set by
``--ckpt_policy`` internal and its nested forms), and the layer must actually
be recomputed during backward. On CPU in float64 and float32. Nils's tests/test_checkpoint_policy.py covers the
policies on whole models.
"""

# Third-party
import pytest
import torch
import torch.utils.checkpoint

# First-party
from neural_lam import checkpointing
from neural_lam.bipartite_attention import BipartiteEdgeAttention

from neural_lam.interaction_net import (
    FlexibleNet,
    InteractionNet,
    PropagationNet,
)
from neural_lam.sparse_attention import StaticEdgeInteractionNet

N_SEND, N_REC, M, D, B = 7, 5, 16, 8, 2


def _edges(generator):
    senders = torch.randint(0, N_SEND, (M,), generator=generator)
    # Every receiver has at least one incoming edge
    receivers = torch.cat(
        (
            torch.arange(N_REC),
            torch.randint(0, N_REC, (M - N_REC,), generator=generator),
        )
    )
    return torch.stack((senders, receivers))


def _layers():
    generator = torch.Generator().manual_seed(3)
    edges = _edges(generator)
    torch.manual_seed(5)
    return {
        "interaction": InteractionNet(edges, D, num_rec=N_REC),
        "interaction-no-edge-update": InteractionNet(
            edges, D, update_edges=False, num_rec=N_REC
        ),
        "interaction-chunked": InteractionNet(
            edges,
            D,
            edge_chunk_sizes=[6, 10],
            aggr_chunk_sizes=[2, 3],
            num_rec=N_REC,
        ),
        "interaction-conditional": InteractionNet(
            edges, D, num_rec=N_REC, cond_dim=4
        ),
        "propagation": PropagationNet(edges, D, num_rec=N_REC),
        "flexible-propagation": FlexibleNet(edges, D, 6, 4, num_rec=N_REC),
        "flexible-interaction": FlexibleNet(
            edges, D, 6, 4, num_rec=N_REC, propagation=False
        ),
        "static-edge-interaction": StaticEdgeInteractionNet(edges, D),
        # Sparse attention (--attention_sites): same-level form with returned
        # edges, and the bipartite form with the edge features as score bias
        "attention-key-value": BipartiteEdgeAttention(
            edges, D, D, D, 2, num_rec=N_REC, return_edges=True
        ),
        "attention-bias-aggregate": BipartiteEdgeAttention(
            edges, D, 6, 4, 2, residual="aggregate", edge_mode="bias"
        ),
    }


def _inputs(layer, dtype):
    generator = torch.Generator().manual_seed(11)
    if isinstance(layer, FlexibleNet) or (
        isinstance(layer, BipartiteEdgeAttention) and layer.edge_mode == "bias"
    ):
        dims = (D, 6, 4)
    else:
        dims = (D, D, D)
    send, rec, edge = (
        torch.randn(
            B, rows, dim, generator=generator, dtype=dtype, requires_grad=True
        )
        for rows, dim in zip((N_SEND, N_REC, M), dims)
    )
    emb = None
    edge_mlp = getattr(layer, "edge_mlp", None)
    if (
        getattr(edge_mlp, "cond_dim", None)
        or "Cond" in type(edge_mlp).__name__
    ):
        # (B, 1, cond_dim): broadcast over the rows
        emb = torch.randn(
            B, 1, 4, generator=generator, dtype=dtype, requires_grad=True
        )
    return send, rec, edge, emb


class _Calls:
    """Counts forward calls of a layer's edge MLP.

    The edge MLP, not the node MLP: non-reentrant checkpointing stops the
    recomputation as soon as the last tensor saved for backward exists
    again, which is inside the node MLP, before its forward hook runs.
    An attention layer has no edge MLP; its query projection is counted.
    """

    def __init__(self, layer):
        self.count = 0
        counted = getattr(layer, "edge_mlp", None) or layer.q_proj
        self.handles = [counted.register_forward_hook(self._hook)]

    def _hook(self, *_):
        self.count += 1

    def close(self):
        for handle in self.handles:
            handle.remove()


def _run(layer, dtype, checkpoint):
    layer.zero_grad(set_to_none=True)
    layer.ckpt_inner = checkpoint
    inputs = _inputs(layer, dtype)
    calls = _Calls(layer)
    output = layer(*inputs)
    outputs = output if isinstance(output, tuple) else (output,)
    forward_calls = calls.count
    loss = sum(
        (
            value
            * torch.linspace(-1, 2, value.numel(), dtype=dtype).view_as(value)
        ).sum()
        for value in outputs
    )
    loss.backward()
    calls.close()
    gradients = [value.grad for value in inputs if value is not None]
    gradients += [p.grad for p in layer.parameters()]
    return outputs, gradients, forward_calls, calls.count


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("name", list(_layers()))
def test_layer_checkpointing_changes_nothing_but_recomputes(name, dtype):
    layer = _layers()[name].to(dtype).train()
    plain = _run(layer, dtype, checkpoint=False)
    checkpointed = _run(layer, dtype, checkpoint=True)
    for expected, actual in zip(plain[0], checkpointed[0]):
        assert torch.equal(expected, actual), f"{name}: output differs"
    assert len(plain[1]) == len(checkpointed[1])
    for index, (expected, actual) in enumerate(zip(plain[1], checkpointed[1])):
        assert expected is not None and actual is not None, (name, index)
        assert torch.equal(
            expected, actual
        ), f"{name}: gradient {index} differs"
    # Without checkpointing the edge MLP runs once; with it, again in
    # backward
    assert plain[2] == plain[3] == checkpointed[2] > 0
    assert checkpointed[3] == 2 * checkpointed[2], name


@pytest.mark.parametrize("mode", ["eval", "no_grad"])
def test_no_recomputation_outside_training(mode):
    layer = _layers()["interaction"].double()
    layer.ckpt_inner = True
    send, rec, edge, _ = _inputs(layer, torch.float64)
    calls = _Calls(layer)
    if mode == "eval":
        layer.eval()
        output = layer(send, rec, edge)
        sum(value.sum() for value in output).backward()
    else:
        layer.train()
        with torch.no_grad():
            layer(send, rec, edge)
    calls.close()
    assert calls.count == 1


def test_nested_in_a_step_checkpoint():
    """Policy unroll+internal: layers checkpointed inside a checkpointed step."""
    layers = _layers()
    first, second = (
        layers["interaction"].double(),
        layers["propagation"].double(),
    )

    def step(send, rec, edge):
        rec, edge = first(send, rec, edge)
        rec, edge = second(send, rec, edge)
        return rec.square().sum() + edge.sum()

    results = []
    for layer_checkpoint in (False, True):
        for module in (first, second):
            module.zero_grad(set_to_none=True)
            module.ckpt_inner = layer_checkpoint
        send, rec, edge, _ = _inputs(first, torch.float64)
        calls = [_Calls(first), _Calls(second)]
        loss = torch.utils.checkpoint.checkpoint(
            step, send, rec, edge, use_reentrant=False
        )
        loss.backward()
        counts = [c.count for c in calls]
        for c in calls:
            c.close()
        grads = [send.grad, rec.grad, edge.grad] + [
            p.grad for module in (first, second) for p in module.parameters()
        ]
        results.append((loss.detach(), grads, counts))
    (loss_a, grads_a, counts_a), (loss_b, grads_b, counts_b) = results
    assert torch.equal(loss_a, loss_b)
    assert all(torch.equal(a, b) for a, b in zip(grads_a, grads_b))
    # Step checkpoint only: forward + step recompute; nested: + layer recompute
    assert counts_a == [2, 2] and counts_b == [3, 3]


def test_command_line_option():
    # First-party
    from neural_lam.train_model import build_parser

    parser = build_parser()
    assert parser.parse_args([]).ckpt_policy == "auto"
    for value in checkpointing.CKPT_POLICIES:
        arguments = parser.parse_args(["--ckpt_policy", value])
        assert arguments.ckpt_policy == value
    with pytest.raises(SystemExit):
        parser.parse_args(["--ckpt_policy", "block"])


@pytest.mark.parametrize(
    "old, policy",
    [("step", "unroll"), ("layer", "internal"), ("both", "unroll+internal")],
)
def test_older_spelling_maps_onto_the_policy(old, policy):
    """--checkpoint_granularity (hidden) still runs recorded commands."""
    # First-party
    from neural_lam.train_model import build_parser, resolve_legacy_options

    parser = build_parser()
    assert "--checkpoint_granularity" not in parser.format_help()
    arguments = parser.parse_args(["--checkpoint_granularity", old])
    assert resolve_legacy_options(arguments).ckpt_policy == policy
    clash = parser.parse_args(
        ["--checkpoint_granularity", old, "--ckpt_policy", "latent"]
    )
    with pytest.raises(ValueError):
        resolve_legacy_options(clash)


def test_grad_checkpointing_is_the_policy_unroll():
    # First-party
    from neural_lam.train_model import build_parser, resolve_legacy_options

    def policy(*options):
        arguments = build_parser().parse_args(
            ["--grad_checkpointing", *options]
        )
        return resolve_legacy_options(arguments).ckpt_policy

    assert policy() == "unroll"
    assert policy("--ckpt_policy", "latent+internal") == "latent+internal"
    for contradiction in ("off", "internal"):
        with pytest.raises(ValueError, match="contradicts"):
            policy("--ckpt_policy", contradiction)


def test_older_determinism_spelling():
    # First-party
    from neural_lam.train_model import build_parser, resolve_legacy_options

    parser = build_parser()
    assert parser.parse_args([]).deterministic == "off"
    assert "--non_deterministic" not in parser.format_help()
    arguments = parser.parse_args(
        ["--non_deterministic", "--deterministic", "on"]
    )
    assert resolve_legacy_options(arguments).deterministic == "off"
