"""Reference tests for BipartiteEdgeAttention.

The reference is an explicit loop over samples, receivers, heads and incoming
edges. It reuses only the layer's parameter tensors and its node MLP, so it
checks the attention equations independently of the gather/scatter code:

    q_i  = W_Q h_i + b_Q
    k_ji = W_K h_j  (+ W_E  e_ji)        v_ji = W_V h_j  (+ W_E' e_ji)
    s_ji = q_i . k_ji / sqrt(d_k)  (+ w_h . e_ji)
    a_i  = concat_heads  sum_{j->i} softmax_j(s_ji) v_ji
    h_i' = h_i + MLP([h_i, a_i])   or   a_i + MLP([h_i, a_i])

Most tests run in float64 so that the comparison is tight and one default
AdamW step is not disturbed by float32 round-off.
"""

# Standard library
import copy
import math

# Third-party
import pytest
import torch
import torch.nn.functional as F

# First-party
from neural_lam.bipartite_attention import BACKENDS, BipartiteEdgeAttention

# The float64 reference tests below run the PyTorch backends; the triton
# kernels compute in float32 and are tested in test_triton_attention.py
TORCH_BACKENDS = tuple(b for b in BACKENDS if b != "triton")

# torch < 2.7: the CPU code generator of torch.compile (inductor C++) fails
# on the backward of scatter additions (an AssertionError in PyTorch's code
# generator); torch 2.7 compiles them. These tests run on CPU tensors.
OLD_TORCH_CPU_COMPILE = tuple(
    int(x) for x in torch.__version__.split("+")[0].split(".")[:2]
) < (2, 7)
xfail_old_cpu_compile = pytest.mark.xfail(
    OLD_TORCH_CPU_COMPILE,
    reason="torch < 2.7 inductor CPU backend fails on scatter backward",
    strict=False,
)
from neural_lam.sparse_attention import StaticEdgeAttention

# Bipartite fixture: 5 senders, 6 receivers, different widths everywhere.
# In-degrees of the receivers: 4, 3, 0, 1, 3, 0. Receivers 2 and 5 have no
# incoming edge, and 5 is the last index, so a receiver count derived from
# the edge list (max + 1 = 5) would be wrong. Edge 3->1 appears twice.
SENDERS = [0, 1, 2, 4, 3, 3, 1, 0, 2, 4, 1]
RECEIVERS = [0, 0, 0, 0, 1, 1, 1, 3, 4, 4, 4]
ISOLATED = (2, 5)
B, N_SEND, N_REC = 2, 5, 6
SEND_DIM, REC_DIM, EDGE_DIM, HEADS = 12, 8, 6, 2

RESIDUALS = ["receiver", "aggregate"]


def assert_close(actual, expected, atol=1e-10, rtol=1e-9):
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


@pytest.fixture
def edge_index():
    return torch.tensor([SENDERS, RECEIVERS], dtype=torch.long)


def make_layer(edge_index, residual, seed=0, **kwargs):
    torch.manual_seed(seed)
    return BipartiteEdgeAttention(
        edge_index,
        SEND_DIM,
        REC_DIM,
        EDGE_DIM,
        HEADS,
        num_rec=N_REC,
        residual=residual,
        **kwargs,
    ).double()


def make_inputs(seed, out_dim, num_edges=len(SENDERS)):
    gen = torch.Generator().manual_seed(seed)
    send = torch.randn(B, N_SEND, SEND_DIM, generator=gen).double()
    rec = torch.randn(B, N_REC, REC_DIM, generator=gen).double()
    edges = torch.randn(B, num_edges, EDGE_DIM, generator=gen).double()
    target = torch.randn(B, N_REC, out_dim, generator=gen).double()
    return send, rec, edges, target


def reference_aggregate(layer, send, rec, edges, edge_index):
    """a_i for every sample and receiver, by explicit loops."""
    sender, receiver = edge_index.tolist()
    d_k = layer.head_dim
    query = F.linear(rec, layer.q_proj.weight, layer.q_proj.bias)
    key = F.linear(send, layer.k_proj.weight, layer.k_proj.bias)
    value = F.linear(send, layer.v_proj.weight, layer.v_proj.bias)
    key_edge = F.linear(edges, layer.k_edge.weight)
    value_edge = F.linear(edges, layer.v_edge.weight)

    samples = []
    for b in range(rec.shape[0]):
        rows = []
        for i in range(rec.shape[1]):
            incoming = [m for m, r in enumerate(receiver) if r == i]
            if not incoming:
                rows.append(rec.new_zeros(layer.out_dim))
                continue
            heads = []
            for h in range(layer.num_heads):
                sl = slice(h * d_k, (h + 1) * d_k)
                keys, values = [], []
                for m in incoming:
                    keys.append(key[b, sender[m], sl] + key_edge[b, m, sl])
                    values.append(
                        value[b, sender[m], sl] + value_edge[b, m, sl]
                    )
                scores = torch.stack(keys) @ query[b, i, sl] / math.sqrt(d_k)
                weights = torch.softmax(scores, dim=0)
                heads.append(weights @ torch.stack(values))
            rows.append(torch.cat(heads))
        samples.append(torch.stack(rows))
    return torch.stack(samples)


def reference_forward(layer, send, rec, edges, edge_index):
    aggr = reference_aggregate(layer, send, rec, edges, edge_index)
    update = layer.aggr_mlp(torch.cat((rec, aggr), dim=-1))
    return (rec if layer.residual == "receiver" else aggr) + update


def loss_fn(output, target):
    weights = torch.linspace(
        0.5, 1.5, output.shape[-1], dtype=output.dtype, device=output.device
    )
    return ((output - target) ** 2 * weights).mean()


@pytest.mark.parametrize("backend", TORCH_BACKENDS)
@pytest.mark.parametrize("residual", RESIDUALS)
def test_training_step_matches_reference(
    edge_index, residual, backend
):
    """Outputs, loss, input + parameter gradients and one AdamW update."""
    layer = make_layer(
        edge_index, residual, seed=41, backend=backend
    )
    reference = copy.deepcopy(layer)
    out_dim = REC_DIM if residual == "receiver" else SEND_DIM
    assert layer.out_dim == out_dim
    inputs = make_inputs(1, out_dim)
    target = inputs[3]

    send, rec, edges = (t.clone().requires_grad_() for t in inputs[:3])
    r_send, r_rec, r_edges = (t.clone().requires_grad_() for t in inputs[:3])

    out = layer(send, rec, edges)
    ref_out = reference_forward(reference, r_send, r_rec, r_edges, edge_index)
    assert out.shape == (B, N_REC, out_dim)
    assert_close(out, ref_out)

    loss = loss_fn(out, target)
    ref_loss = loss_fn(ref_out, target)
    assert_close(loss, ref_loss)

    loss.backward()
    ref_loss.backward()
    assert_close(send.grad, r_send.grad)
    assert_close(rec.grad, r_rec.grad)
    assert_close(edges.grad, r_edges.grad)
    ref_params = dict(reference.named_parameters())
    for name, param in layer.named_parameters():
        assert param.grad is not None, name
        assert param.grad.abs().max() > 0, name
        assert_close(param.grad, ref_params[name].grad)

    opt = torch.optim.AdamW(layer.parameters(), lr=1e-3)
    ref_opt = torch.optim.AdamW(reference.parameters(), lr=1e-3)
    opt.step()
    ref_opt.step()
    for name, param in layer.named_parameters():
        assert_close(param, ref_params[name])


@pytest.mark.parametrize("backend", TORCH_BACKENDS)
@pytest.mark.parametrize("residual", RESIDUALS)
def test_receivers_without_edges(edge_index, residual, backend):
    """a_i = 0, so the output is h_i + MLP([h_i, 0]) or MLP([h_i, 0])."""
    layer = make_layer(
        edge_index, residual, seed=43, backend=backend
    )
    send, rec, edges, _ = make_inputs(2, layer.out_dim)
    out = layer(send, rec, edges)
    for i in ISOLATED:
        zero_aggr = rec.new_zeros(B, layer.out_dim)
        update = layer.aggr_mlp(torch.cat((rec[:, i], zero_aggr), dim=-1))
        expected = rec[:, i] + update if residual == "receiver" else update
        assert_close(out[:, i], expected)


def test_receiver_count_comes_from_the_inputs(edge_index):
    """Without num_rec, trailing receivers without edges still work."""
    torch.manual_seed(47)
    layer = BipartiteEdgeAttention(
        edge_index, SEND_DIM, REC_DIM, EDGE_DIM, HEADS
    ).double()
    assert layer.min_rec == N_REC - 1  # the edge list alone is one short
    send, rec, edges, _ = make_inputs(3, REC_DIM)
    out = layer(send, rec, edges)
    assert out.shape == (B, N_REC, REC_DIM)
    assert_close(out, reference_forward(layer, send, rec, edges, edge_index))


@pytest.mark.parametrize("backend", TORCH_BACKENDS)
@pytest.mark.parametrize("residual", RESIDUALS)
def test_edge_order_permutation(edge_index, residual, backend):
    """Reordering edges (with their features) must not change anything."""
    layer = make_layer(
        edge_index, residual, seed=53, backend=backend
    )
    perm = torch.randperm(edge_index.shape[1])
    permuted = make_layer(
        edge_index[:, perm], residual, backend=backend
    )
    permuted.load_state_dict(layer.state_dict())

    inputs = make_inputs(4, layer.out_dim)
    target = inputs[3]
    send, rec, edges = (t.clone().requires_grad_() for t in inputs[:3])
    p_send, p_rec = (t.clone().requires_grad_() for t in inputs[:2])
    p_edges = inputs[2][:, perm].clone().requires_grad_()

    out = layer(send, rec, edges)
    p_out = permuted(p_send, p_rec, p_edges)
    assert_close(out, p_out)

    loss_fn(out, target).backward()
    loss_fn(p_out, target).backward()
    assert_close(send.grad, p_send.grad)
    assert_close(rec.grad, p_rec.grad)
    assert_close(edges.grad[:, perm], p_edges.grad)
    p_params = dict(permuted.named_parameters())
    for name, param in layer.named_parameters():
        assert_close(param.grad, p_params[name].grad)


@pytest.mark.parametrize("backend", TORCH_BACKENDS)
@pytest.mark.parametrize("residual", RESIDUALS)
def test_samples_are_independent(edge_index, residual, backend):
    layer = make_layer(
        edge_index, residual, seed=59, backend=backend
    )
    send, rec, edges, _ = make_inputs(5, layer.out_dim)
    batched = layer(send, rec, edges)
    for b in range(B):
        one = slice(b, b + 1)
        assert_close(batched[one], layer(send[one], rec[one], edges[one]))


def test_reproduces_static_edge_attention():
    """Same node set, one width, receiver residual: the decoder layer."""
    senders = [1, 2, 3, 5, 0, 4, 4, 0, 2, 3, 1, 4, 0]
    receivers = [0, 0, 0, 0, 1, 1, 1, 3, 4, 4, 4, 5, 5]
    index = torch.tensor([senders, receivers], dtype=torch.long)
    nodes_n, dim, heads = 6, 8, 2

    torch.manual_seed(67)
    original = StaticEdgeAttention(index, dim, heads)
    general = BipartiteEdgeAttention(
        index,
        dim,
        dim,
        dim,
        heads,
        key_bias=True,
        value_bias=True,
        return_edges=True,
    )
    general.load_state_dict(original.state_dict())  # same parameter names

    gen = torch.Generator().manual_seed(7)
    nodes0 = torch.randn(B, nodes_n, dim, generator=gen)
    edges0 = torch.randn(B, len(senders), dim, generator=gen)
    target = torch.randn(B, nodes_n, dim, generator=gen)

    nodes = nodes0.clone().requires_grad_()
    edges = edges0.clone().requires_grad_()
    o_nodes = nodes0.clone().requires_grad_()
    o_edges = edges0.clone().requires_grad_()

    out, out_edges = general(nodes, nodes, edges)
    o_out, _ = original(o_nodes, o_nodes, o_edges)
    assert out_edges is edges
    assert_close(out, o_out, atol=1e-5, rtol=1e-4)

    loss_fn(out, target).backward()
    loss_fn(o_out, target).backward()
    assert_close(nodes.grad, o_nodes.grad, atol=1e-5, rtol=1e-4)
    assert_close(edges.grad, o_edges.grad, atol=1e-5, rtol=1e-4)
    o_params = dict(original.named_parameters())
    for name, param in general.named_parameters():
        assert_close(param.grad, o_params[name].grad, atol=1e-5, rtol=1e-4)


def test_default_parameters_and_count(edge_index):
    """No key or value bias by default; parameter count as documented."""
    layer = make_layer(edge_index, "aggregate")
    assert layer.k_proj.bias is None and layer.v_proj.bias is None
    out = SEND_DIM
    attention = REC_DIM * out + out + 2 * SEND_DIM * out
    attention += 2 * EDGE_DIM * out  # edge features in keys and values
    # Linear, SiLU, Linear, LayerNorm
    mlp = (REC_DIM + out) * out + out + out * out + out + 2 * out
    assert sum(p.numel() for p in layer.parameters()) == attention + mlp


def test_invalid_configuration_is_rejected(edge_index):
    def build(**kwargs):
        args = {"num_heads": HEADS}
        args.update(kwargs)
        return BipartiteEdgeAttention(
            edge_index, SEND_DIM, REC_DIM, EDGE_DIM, **args
        )

    with pytest.raises(ValueError):
        build(num_heads=3)  # 8 is not divisible by 3
    with pytest.raises(ValueError):
        build(residual="sender")
    with pytest.raises(ValueError):
        build(num_rec=N_REC - 2)  # edge list needs at least 5 receivers

    layer = build(num_rec=N_REC).double()
    send, rec, edges, _ = make_inputs(8, REC_DIM)
    with pytest.raises(ValueError):
        layer(send, rec[:, :-1], edges)  # one receiver missing
    with pytest.raises(ValueError):
        layer(send[:, :-1], rec, edges)  # sender index out of range


CUDA = pytest.param(
    "cuda",
    marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA GPU required"
    ),
)


@pytest.mark.parametrize("device", ["cpu", CUDA])
@pytest.mark.parametrize("residual", RESIDUALS)
def test_bf16_autocast_training_step(edge_index, residual, device):
    """bf16 autocast forward/backward stays close to the float32 loop.

    Errors are measured relative to the largest reference entry. On CPU they
    are below 0.9% for outputs and 1.6% for gradients over 20 seeds, so 5%
    leaves a margin without hiding a wrong formula.
    """
    layer = make_layer(edge_index, residual, seed=71)
    layer = layer.float().to(device)
    inputs = [t.float().to(device) for t in make_inputs(9, layer.out_dim)]
    target = inputs[3]

    send, rec, edges = (t.clone().requires_grad_() for t in inputs[:3])
    with torch.autocast(device, dtype=torch.bfloat16):
        out = layer(send, rec, edges)
        loss = loss_fn(out.float(), target)
    loss.backward()

    r_send, r_rec, r_edges = (t.clone().requires_grad_() for t in inputs[:3])
    ref_out = reference_forward(
        layer, r_send, r_rec, r_edges, edge_index.to(device)
    )
    ref_loss = loss_fn(ref_out, target)
    ref_loss.backward()

    def assert_within(actual, expected, name, fraction=0.05):
        assert torch.isfinite(actual).all(), name
        error = (actual.float() - expected).abs().max().item()
        scale = expected.abs().max().item()
        assert error <= fraction * scale, (name, error, scale)

    assert_within(out, ref_out, "output")
    assert_within(loss, ref_loss, "loss")
    assert_within(send.grad, r_send.grad, "sender gradient")
    assert_within(rec.grad, r_rec.grad, "receiver gradient")
    assert_within(edges.grad, r_edges.grad, "edge gradient")


# At most one incoming edge per receiver, like the down edges of a hierarchy
# (one parent per node). Receivers 2 and 5 have none.
SINGLE_SENDERS = [3, 0, 4, 1]
SINGLE_RECEIVERS = [0, 1, 3, 4]


def run_training_step(layer, inputs):
    send, rec, edges = (t.clone().requires_grad_() for t in inputs[:3])
    output = layer(send, rec, edges)
    loss_fn(output, inputs[3]).backward()
    return output, (send.grad, rec.grad, edges.grad)


@pytest.mark.parametrize("residual", RESIDUALS)
def test_single_edge_receivers_skip_the_scores(residual):
    """
    With at most one edge per receiver the softmax is exactly 1, so the
    layer skips queries, keys and the softmax. Outputs and all gradients must
    be bitwise equal to the general path, which is forced on a copy.
    """
    edge_index = torch.tensor([SINGLE_SENDERS, SINGLE_RECEIVERS])
    fast = make_layer(edge_index, residual)
    assert fast.single_edge
    frozen = {n for n, p in fast.named_parameters() if not p.requires_grad}
    expected = {"q_proj.weight", "q_proj.bias", "k_proj.weight"}
    expected.add("k_edge.weight")
    assert frozen == expected

    general = copy.deepcopy(fast)
    general.single_edge = False
    inputs = make_inputs(0, fast.out_dim, num_edges=len(SINGLE_SENDERS))
    out_fast, grads_fast = run_training_step(fast, inputs)
    out_general, grads_general = run_training_step(general, inputs)

    assert torch.equal(out_fast, out_general)
    for g_fast, g_general in zip(grads_fast, grads_general):
        assert torch.equal(g_fast, g_general)
    general_params = dict(general.named_parameters())
    for name, param in fast.named_parameters():
        if name in frozen:
            assert param.grad is None and general_params[name].grad is None
        else:
            # DDP needs a gradient for every trainable parameter
            assert param.grad is not None, name
            assert torch.equal(param.grad, general_params[name].grad), name

    # The edge features keep a gradient (they enter the values); the edge
    # embedder upstream needs one for DDP
    assert grads_fast[2] is not None and grads_fast[2].abs().max() > 0

    # And it still matches the explicit reference
    send, rec, edges, _ = inputs
    assert_close(
        out_fast, reference_forward(fast, send, rec, edges, edge_index)
    )


def test_general_path_when_any_receiver_has_several_edges(edge_index):
    layer = make_layer(edge_index, "receiver")
    assert not layer.single_edge
    assert all(p.requires_grad for p in layer.parameters())


@pytest.mark.parametrize("backend", TORCH_BACKENDS)
def test_receiver_count_comes_from_the_inputs_for_every_backend(
    edge_index, backend
):
    """Trailing receivers without edges, unknown at construction."""
    torch.manual_seed(47)
    layer = BipartiteEdgeAttention(
        edge_index, SEND_DIM, REC_DIM, EDGE_DIM, HEADS, backend=backend
    ).double()
    send, rec, edges, _ = make_inputs(3, REC_DIM)
    out = layer(send, rec, edges)
    assert out.shape == (B, N_REC, REC_DIM)
    assert_close(out, reference_forward(layer, send, rec, edges, edge_index))


def test_backends_keep_the_checkpoint_format(edge_index):
    """Same parameters and state_dict keys: checkpoints load across backends."""
    layers = [
        make_layer(edge_index, "receiver", backend=backend)
        for backend in TORCH_BACKENDS
    ]
    keys = [list(layer.state_dict()) for layer in layers]
    assert all(k == keys[0] for k in keys)
    for layer in layers[1:]:
        layer.load_state_dict(layers[0].state_dict())


@xfail_old_cpu_compile
@pytest.mark.parametrize("backend", TORCH_BACKENDS)
def test_compiled_aggregation_matches_reference(edge_index, backend):
    """torch.compile of the aggregation: same outputs and gradients."""
    layer = make_layer(
        edge_index, "receiver", seed=61, backend=backend,
        compile_aggregation=True,
    )
    reference = copy.deepcopy(layer)
    reference.compile_aggregation = False
    inputs = make_inputs(6, layer.out_dim)
    outs, grads = [], []
    for net in (layer, reference):
        send, rec, edges = (t.clone().requires_grad_() for t in inputs[:3])
        out = net(send, rec, edges)
        loss_fn(out, inputs[3]).backward()
        outs.append(out)
        grads.append([send.grad, rec.grad, edges.grad])
        grads[-1] += [p.grad for p in net.parameters()]
    assert_close(outs[0], outs[1])
    for a, b in zip(*grads):
        assert_close(a, b)
    send, rec, edges, _ = inputs
    assert_close(
        outs[1], reference_forward(reference, send, rec, edges, edge_index)
    )


ASSOC = [
    {"edge_assoc": True},
    {"sender_assoc": True},
    {"edge_assoc": True, "sender_assoc": True},
]


@pytest.mark.parametrize("assoc", ASSOC)
@pytest.mark.parametrize("backend", TORCH_BACKENDS)
@pytest.mark.parametrize("residual", RESIDUALS)
@pytest.mark.parametrize("biases", [False, True])
def test_associative_variants_compute_the_same_function(
    edge_index, assoc, backend, residual, biases
):
    """
    edge_assoc / sender_assoc move projections from edges and senders to the
    receivers (associativity): outputs, input gradients and parameter
    gradients equal the default layer and the loop reference.
    """
    kw = {"key_bias": biases, "value_bias": biases, "backend": backend}
    default = make_layer(edge_index, residual, seed=67, **kw)
    variant = make_layer(edge_index, residual, seed=67, **kw, **assoc)
    inputs = make_inputs(9, default.out_dim)
    out_default, grads_default = run_training_step(default, inputs)
    out_variant, grads_variant = run_training_step(variant, inputs)

    assert_close(out_variant, out_default)
    for a, b in zip(grads_variant, grads_default):
        assert_close(a, b)
    default_params = dict(default.named_parameters())
    for name, param in variant.named_parameters():
        expected = default_params[name].grad
        if name == "k_proj.bias":
            # The softmax cancels a key bias: its gradient is zero (up to
            # round-off) in both
            assert param.grad.abs().max() < 1e-12
            assert expected.abs().max() < 1e-12
        else:
            assert_close(param.grad, expected)
    send, rec, edges, _ = inputs
    assert_close(
        out_variant, reference_forward(variant, send, rec, edges, edge_index)
    )


@xfail_old_cpu_compile
@pytest.mark.parametrize("assoc", ASSOC)
def test_associative_variants_compile(edge_index, assoc):
    variant = make_layer(
        edge_index, "receiver", seed=71, compile_aggregation=True, **assoc
    )
    eager = copy.deepcopy(variant)
    eager.compile_aggregation = False
    inputs = make_inputs(10, variant.out_dim)
    out_compiled, grads_compiled = run_training_step(variant, inputs)
    out_eager, grads_eager = run_training_step(eager, inputs)
    assert_close(out_compiled, out_eager)
    for a, b in zip(grads_compiled, grads_eager):
        assert_close(a, b)


KEY_VARIANTS = [
    {},
    {"edge_assoc": True},
    {"sender_assoc": True},
    {"edge_assoc": True, "sender_assoc": True},
]


@pytest.mark.parametrize("keys", KEY_VARIANTS)
@pytest.mark.parametrize("backend", TORCH_BACKENDS)
@pytest.mark.parametrize("biases", [False, True])
def test_fold_value_computes_the_same_function(
    edge_index, keys, backend, biases
):
    """
    fold_value folds W_V and W_E' into the node MLP's first layer, with the
    products formed from the parameters: outputs, input gradients and the
    gradients of all parameters equal the default layer.
    """
    kw = {"key_bias": biases, "value_bias": biases, "backend": backend}
    default = make_layer(edge_index, "receiver", seed=73, **kw, **keys)
    folded = make_layer(
        edge_index, "receiver", seed=73, fold_value=True, **kw, **keys
    )
    assert folded.fold_value
    inputs = make_inputs(11, default.out_dim)
    out_default, grads_default = run_training_step(default, inputs)
    out_folded, grads_folded = run_training_step(folded, inputs)
    assert_close(out_folded, out_default)
    for a, b in zip(grads_folded, grads_default):
        assert_close(a, b)
    default_params = dict(default.named_parameters())
    for name, param in folded.named_parameters():
        if name == "k_proj.bias":  # zero gradient (softmax cancels it)
            continue
        assert_close(param.grad, default_params[name].grad)


@pytest.mark.parametrize("biases", [False, True])
def test_fold_value_on_single_edge_receivers(biases):
    edge_index = torch.tensor([SINGLE_SENDERS, SINGLE_RECEIVERS])
    kw = {"key_bias": biases, "value_bias": biases}
    default = make_layer(edge_index, "receiver", seed=79, **kw)
    folded = make_layer(edge_index, "receiver", seed=79, fold_value=True,
                        **kw)
    assert folded.single_edge
    inputs = make_inputs(12, default.out_dim, num_edges=len(SINGLE_SENDERS))
    out_default, grads_default = run_training_step(default, inputs)
    out_folded, grads_folded = run_training_step(folded, inputs)
    assert_close(out_folded, out_default)
    for a, b in zip(grads_folded, grads_default):
        assert_close(a, b)
    default_params = dict(default.named_parameters())
    for name, param in folded.named_parameters():
        if param.requires_grad:  # frozen query / key layers have none
            assert_close(param.grad, default_params[name].grad)


def test_fold_value_has_no_effect_with_aggregate_residual(edge_index):
    """a_i is part of the output: nothing to fold, the layer is unchanged."""
    default = make_layer(edge_index, "aggregate", seed=83)
    flagged = make_layer(edge_index, "aggregate", seed=83, fold_value=True)
    assert not flagged.fold_value
    send, rec, edges, _ = make_inputs(13, default.out_dim)
    assert torch.equal(flagged(send, rec, edges), default(send, rec, edges))
