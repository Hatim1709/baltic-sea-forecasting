"""Tests of --compile_layers (neural_lam/compile_layers.py), run on CPU"""

# Standard library
import gc
import os
import shutil
import sys
import weakref

# Third-party
import pytest
import torch

# First-party
from neural_lam import checkpointing, utils
from neural_lam.bipartite_attention import BipartiteEdgeAttention
from neural_lam.compile_layers import compile_layers
from neural_lam.interaction_net import InteractionNet

sys.path.insert(0, os.path.dirname(__file__))
# Third-party
# pylint: disable=wrong-import-position
from test_checkpoint_policy import (  # noqa: E402
    BATCH,
    DIM,
    NUM_NODES,
    _forward_backward,
    _make_cases,
    _rand,
    _same_level_edges,
)

pytestmark = pytest.mark.skipif(
    shutil.which("g++") is None,
    reason="torch.compile on CPU needs a C++ compiler",
)
# Cases: interaction, interaction without edge update, propagation, flexible x2
CASES = [0, 2, 3]


@pytest.fixture(autouse=True)
def _fresh_dynamo():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


@pytest.mark.parametrize("case_index", CASES)
def test_layer_has_no_graph_breaks(case_index):
    """The whole layer body is one graph (the num_rec fix, d1a7b05).
    Kept before the compile tests: dynamo's explain reports nothing once a
    selective-checkpoint run has gone through it in the same process."""
    _, layer, inputs = _make_cases()[case_index]
    inputs = [x.detach().clone() for x in inputs]
    report = torch._dynamo.explain(layer._forward_impl)(*inputs)
    assert report.graph_break_count == 0, report.break_reasons


@pytest.mark.parametrize("case_index", CASES)
@pytest.mark.parametrize("ckpt", [False, True, checkpointing.SELECTIVE])
def test_compiled_layer_matches_eager(case_index, ckpt):
    """Outputs and gradients are unchanged, also under each layer policy"""
    _, layer, inputs = _make_cases()[case_index]
    layer.ckpt_inner = ckpt
    reference = _forward_backward(layer, inputs)
    assert compile_layers(layer) == 1
    checkpointing.reset_counts()
    compiled = _forward_backward(layer, inputs)
    for new_group, ref_group in zip(compiled, reference):
        for new, ref in zip(new_group, ref_group):
            torch.testing.assert_close(new, ref, rtol=1e-7, atol=1e-9)
    # the audit counters still see every execution (1, or 2 with recompute)
    expected = 1 if ckpt is False else 2
    assert checkpointing.get_counts()["layer_calls"] == expected


def _attention_case(edge_mode, device="cpu"):
    """A same-level attention layer (key_value) or a bipartite one with the
    edge features as score bias, with inputs in float64."""
    edge_index = _same_level_edges()
    torch.manual_seed(7)
    if edge_mode == "key_value":
        layer = BipartiteEdgeAttention(
            edge_index, DIM, DIM, DIM, 2, return_edges=True
        )
        dims = (DIM, DIM, DIM)
    else:
        layer = BipartiteEdgeAttention(
            edge_index,
            DIM,
            2 * DIM,
            DIM // 2,
            2,
            num_rec=NUM_NODES,
            residual="aggregate",
            edge_mode="bias",
        )
        dims = (DIM, 2 * DIM, DIM // 2)
    rows = (NUM_NODES, NUM_NODES, edge_index.shape[1])
    inputs = [
        _rand(BATCH, count, dim, seed=20 + index)
        for index, (count, dim) in enumerate(zip(rows, dims))
    ]
    inputs = [value.to(device) for value in inputs]
    return layer.double().train().to(device), inputs


def _attention_forward_backward(layer, inputs):
    leaves = [value.clone().requires_grad_(True) for value in inputs]
    layer.zero_grad()
    output = layer(*leaves)
    nodes = output[0] if isinstance(output, tuple) else output
    (nodes**2).sum().backward()
    return (
        [nodes.detach()]
        + [leaf.grad.clone() for leaf in leaves]
        + [parameter.grad.clone() for parameter in layer.parameters()]
    )


@pytest.mark.parametrize("edge_mode", ["key_value", "bias"])
def test_attention_layer_has_no_graph_breaks(edge_mode):
    layer, inputs = _attention_case(edge_mode)
    report = torch._dynamo.explain(layer._forward_impl)(*inputs)
    assert report.graph_break_count == 0, report.break_reasons


# On the CPU, torch 2.6 cannot generate code for the sum over the edges of a
# receiver in the softmax (its tiled C++ kernel has no scatter-add), so the
# compiler stops with an error there. A numerical difference still fails.
ATTENTION_DEVICES = [
    pytest.param(
        "cpu",
        marks=pytest.mark.xfail(
            raises=torch._dynamo.exc.BackendCompilerFailed,
            strict=False,
            reason="torch 2.6 CPU code generation: no scatter-add in the "
            "tiled kernel",
        ),
    ),
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="needs a GPU"
        ),
    ),
]


@pytest.mark.parametrize("device", ATTENTION_DEVICES)
@pytest.mark.parametrize("edge_mode", ["key_value", "bias"])
@pytest.mark.parametrize("ckpt", [False, True])
def test_compiled_attention_layer_matches_eager(edge_mode, ckpt, device):
    """--compile_layers reaches the attention layers of --attention_sites:
    outputs and gradients are unchanged, with and without the per-layer
    checkpoint."""
    layer, inputs = _attention_case(edge_mode, device)
    layer.ckpt_inner = ckpt
    reference = _attention_forward_backward(layer, inputs)
    assert compile_layers(layer) == 1
    checkpointing.reset_counts()
    compiled = _attention_forward_backward(layer, inputs)
    for new, ref in zip(compiled, reference):
        torch.testing.assert_close(new, ref, rtol=1e-7, atol=1e-9)
    assert checkpointing.get_counts()["layer_calls"] == (2 if ckpt else 1)


def test_compile_layers_can_be_switched_off_again():
    _, layer, inputs = _make_cases()[0]
    eager = layer._forward_impl
    compile_layers(layer)
    assert layer._forward_impl is not eager
    compile_layers(layer, enabled=False)
    assert layer._forward_impl == eager
    assert not hasattr(layer, "_forward_impl_eager")


def test_stack_under_step_checkpoint_matches_eager_and_all_layers_compile():
    """A processor-like stack of layers, nested in a step-level checkpoint"""
    edge_index = _same_level_edges()
    seq = utils.make_gnn_seq(edge_index, 10, 1, DIM).double().train()
    nodes = _rand(BATCH, NUM_NODES, DIM, seed=1)
    edges = _rand(BATCH, edge_index.shape[1], DIM, seed=2)

    def run():
        x = nodes.clone().requires_grad_(True)
        seq.zero_grad()
        out, _ = torch.utils.checkpoint.checkpoint(
            seq, x, edges, use_reentrant=False
        )
        (out**2).sum().backward()
        return [x.grad.clone()] + [p.grad.clone() for p in seq.parameters()]

    reference = run()
    assert compile_layers(seq) == 10
    # 10 layers exceed dynamo's default limit of 8 graphs per function
    assert torch._dynamo.config.cache_size_limit >= 10
    for new, ref in zip(run(), reference):
        torch.testing.assert_close(new, ref, rtol=1e-7, atol=1e-9)


@pytest.fixture
def one_process_group(tmp_path):
    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{tmp_path}/store", rank=0, world_size=1
    )
    yield
    torch.distributed.destroy_process_group()


class _Step(torch.nn.Module):
    """A forecast step: one layer, optionally as a checkpointed block"""

    def __init__(self, layer, checkpointed):
        super().__init__()
        self.layer = layer
        self.checkpointed = checkpointed

    def forward(self, *inputs):
        if not self.checkpointed:
            return self.layer(*inputs)
        return torch.utils.checkpoint.checkpoint(
            self.layer, *inputs, use_reentrant=False
        )


@pytest.mark.parametrize("step", [False, True])
@pytest.mark.parametrize("inner", [False, True])
def test_compiled_checkpoints_work_inside_ddp(one_process_group, inner, step):
    """
    In DDP's forward pass torch.compile splits graphs at gradient buckets, in
    the recomputation it does not (CheckpointError in every compiled
    checkpointing run of Lightning's ddp strategy). Needs a layer larger than
    one bucket, and no code generation (aot_eager).
    """
    edge_index = _same_level_edges()
    width = 256
    inputs = [
        _rand(BATCH, n, width, seed=i)
        for i, n in enumerate((NUM_NODES, NUM_NODES, edge_index.shape[1]))
    ]

    def gradients(compiled):
        torch.manual_seed(0)
        layer = InteractionNet(edge_index, width).double()
        assert sum(p.numel() * 8 for p in layer.parameters()) > 2 * 2**20
        layer.ckpt_inner = inner
        if compiled:
            compile_layers(layer, backend="aot_eager")
        ddp = torch.nn.parallel.DistributedDataParallel(
            _Step(layer, step), bucket_cap_mb=1
        )
        out = ddp(*[x.clone().requires_grad_() for x in inputs])
        sum((o**2).sum() for o in out).backward()
        return [p.grad.clone() for p in layer.parameters()]

    for new, ref in zip(gradients(True), gradients(False)):
        torch.testing.assert_close(new, ref, rtol=1e-7, atol=1e-9)


def test_compiled_nested_checkpoints_free_their_tensors():
    """
    With the same tensor as senders and receivers, a compiled layer inside two
    nested checkpoints kept it after backward, in every update.
    """
    edge_index = _same_level_edges()
    torch.manual_seed(0)
    layers = torch.nn.ModuleList(
        InteractionNet(edge_index, 16).double() for _ in range(2)
    )
    seen = []

    def step(nodes, edges):
        for layer in layers:
            seen.append(weakref.ref(nodes))
            nodes, edges = layer(nodes, nodes, edges)
        return nodes

    def update():
        layers.zero_grad()
        nodes = _rand(BATCH, NUM_NODES, 16, seed=1)
        edges = _rand(BATCH, edge_index.shape[1], 16, seed=2)
        out = torch.utils.checkpoint.checkpoint(
            step, nodes, edges, use_reentrant=False
        )
        (out**2).sum().backward()
        return [p.grad.clone() for p in layers.parameters() if p.grad is not None]

    for layer in layers:
        layer.ckpt_inner = True
    reference = update()
    compile_layers(layers, backend="aot_eager")
    seen.clear()
    for _ in range(3):
        for new, ref in zip(update(), reference):
            torch.testing.assert_close(new, ref, rtol=1e-7, atol=1e-9)
    gc.collect()
    assert len(seen) >= 12  # forward and recomputation
    assert not [ref for ref in seen if ref() is not None]
