"""Tests of the fused Triton attention kernels (neural_lam/triton_attention.py).

Run on a GPU, or on the CPU with the Triton interpreter:

    TRITON_INTERPRET=1 python -m pytest tests/test_triton_attention.py

(the variable must be set before Triton is imported). Without either the
tests are skipped. The kernels compute in float32, so the comparisons use
float32 tolerances.
"""

# Standard library
import copy
import itertools

# Third-party
import pytest
import torch

# First-party
from neural_lam import triton_attention
from neural_lam.bipartite_attention import BipartiteEdgeAttention

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
pytestmark = pytest.mark.skipif(
    not triton_attention.available(DEVICE),
    reason="needs Triton with a CUDA device, or TRITON_INTERPRET=1",
)
TOL = {"rtol": 2e-5, "atol": 2e-5}


def reference(q, k, v, e_key, e_value, r, e, sender, receiver, num_rec, scale):
    """Plain PyTorch version of the kernel's function (gather / scatter)"""
    B, _, H, DK = q.shape
    k = k.expand(B, k.shape[1], H, DK)
    v = v.expand(B, v.shape[1], H, v.shape[-1])
    k_j, v_j = k[:, sender], v[:, sender]
    if e_key is not None:
        k_j, v_j = k_j + e_key, v_j + e_value
    s = (q[:, receiver] * k_j).sum(-1)
    if r is not None:
        s = s + (r[:, receiver] * e[:, :, None, :]).sum(-1)
    s = s * scale
    index = receiver[None, :, None].expand_as(s)
    s_max = torch.full((B, num_rec, H), float("-inf"), device=s.device)
    s_max = s_max.scatter_reduce(1, index, s.detach(), "amax")
    exp = (s - s_max[:, receiver]).exp()
    denom = torch.zeros(B, num_rec, H, device=s.device).index_add(
        1, receiver, exp
    )
    a = exp / (denom + 1e-16)[:, receiver]
    out = torch.zeros(B, num_rec, H, v_j.shape[-1], device=s.device)
    out = out.index_add(1, receiver, a[..., None] * v_j)
    if r is None:
        return out, None
    e_out = torch.zeros(B, num_rec, H, e.shape[-1], device=s.device)
    return out, e_out.index_add(1, receiver, a[..., None] * e[:, :, None, :])


def csr(sender, receiver, num_rec):
    order = torch.argsort(receiver, stable=True)
    counts = torch.bincount(receiver, minlength=num_rec)
    rowptr = torch.cat((torch.zeros(1, dtype=torch.long), counts.cumsum(0)))
    return (
        rowptr.to(DEVICE),
        sender[order].contiguous().to(DEVICE),
        order.contiguous().to(DEVICE),
        int(counts.max()),
    )


MODES = ["plain", "edge_terms", "assoc", "edge_terms+assoc"]


@pytest.mark.parametrize(
    "heads,shared,mode",
    [
        (h, s, m)
        for h, s, m in itertools.product((1, 3), (False, True), MODES)
        if not (s and "edge_terms" in m)
    ],
)
def test_kernel_matches_reference(heads, shared, mode):
    """
    Outputs and all input gradients, with receivers without edges (the last
    two), duplicate edges likely, keys/values shared between heads.
    """
    gen = torch.Generator().manual_seed(heads * 10 + len(mode))
    B, Ns, Nr, M, DK, DV, DE = 2, 9, 7, 25, 5, 6, 3
    sender = torch.randint(Ns, (M,), generator=gen)
    receiver = torch.randint(Nr - 2, (M,), generator=gen)
    rowptr, col, eid, max_deg = csr(sender, receiver, Nr)

    def rand(*shape):
        x = torch.randn(*shape, generator=gen).to(DEVICE)
        return x.requires_grad_()

    hk = 1 if shared else heads
    q, k, v = rand(B, Nr, heads, DK), rand(B, Ns, hk, DK), rand(B, Ns, hk, DV)
    e_key = e_value = r = e = None
    if "edge_terms" in mode:
        e_key, e_value = rand(B, M, heads, DK), rand(B, M, heads, DV)
    if "assoc" in mode:
        r, e = rand(B, Nr, heads, DE), rand(B, M, DE)
    inputs = [x for x in (q, k, v, e_key, e_value, r, e) if x is not None]

    out, e_out = triton_attention.fused_edge_attention(
        q, k, v, e_key, e_value, r, e, rowptr, col, eid, 0.37, max_deg
    )
    ref_out, ref_e_out = reference(
        q, k, v, e_key, e_value, r, e, sender.to(DEVICE),
        receiver.to(DEVICE), Nr, 0.37,
    )
    torch.testing.assert_close(out, ref_out, **TOL)
    outputs, ref_outputs = [out], [ref_out]
    if r is not None:
        torch.testing.assert_close(e_out, ref_e_out, **TOL)
        outputs.append(e_out)
        ref_outputs.append(ref_e_out)
    seeds = [torch.randn_like(o) for o in outputs]
    grads = torch.autograd.grad(outputs, inputs, seeds)
    ref_grads = torch.autograd.grad(ref_outputs, inputs, seeds)
    for got, want in zip(grads, ref_grads):
        torch.testing.assert_close(got, want, **TOL)
    # Receivers without incoming edges get exactly zero
    assert out[:, -2:].abs().max() == 0


ASSOC = [
    {},
    {"edge_assoc": True},
    {"edge_assoc": True, "sender_assoc": True},
    {"edge_assoc": True, "fold_value": True},
    {"edge_assoc": True, "sender_assoc": True, "fold_value": True},
]


@pytest.mark.parametrize("flags", ASSOC)
@pytest.mark.parametrize("residual", ["receiver", "aggregate"])
@pytest.mark.parametrize("heads", [1, 2])
@pytest.mark.parametrize("biases", [False, True])
def test_triton_backend_matches_default(flags, residual, heads, biases):
    """The layer with backend="triton" computes the default layer's function
    (outputs, input and parameter gradients), with several sample
    dimensions and receivers without edges at the end."""
    gen = torch.Generator().manual_seed(heads)
    n_send, n_rec, m = 40, 30, 120
    edge_index = torch.stack(
        [
            torch.randint(n_send, (m,), generator=gen),
            torch.randint(n_rec - 3, (m,), generator=gen),
        ]
    )
    kw = dict(residual=residual, key_bias=biases, value_bias=biases, **flags)
    torch.manual_seed(1)
    default = BipartiteEdgeAttention(edge_index, 8, 6, 4, heads, **kw)
    triton_layer = copy.deepcopy(default)
    triton_layer.set_backend("triton")
    default, triton_layer = default.to(DEVICE), triton_layer.to(DEVICE)
    send = torch.randn(2, 3, n_send, 8, generator=gen).to(DEVICE)
    rec = torch.randn(2, 3, n_rec, 6, generator=gen).to(DEVICE)
    edges = torch.randn(2, 3, m, 4, generator=gen).to(DEVICE)

    results = []
    for layer in (default, triton_layer):
        s, r, e = (t.clone().requires_grad_() for t in (send, rec, edges))
        out = layer(s, r, e)
        out.square().mean().backward()
        results.append((out, s.grad, r.grad, e.grad, dict(
            layer.named_parameters())))
    (out_a, *grads_a, params_a), (out_b, *grads_b, params_b) = results
    torch.testing.assert_close(out_b, out_a, **TOL)
    for got, want in zip(grads_b, grads_a):
        torch.testing.assert_close(got, want, **TOL)
    for name, param in params_b.items():
        if name == "k_proj.bias":  # zero gradient: the softmax cancels it
            continue
        torch.testing.assert_close(param.grad, params_a[name].grad, **TOL)


def test_sender_assoc_alone_is_rejected():
    edge_index = torch.tensor([[0, 1, 2], [0, 0, 1]])
    with pytest.raises(ValueError):
        BipartiteEdgeAttention(
            edge_index, 4, 4, 4, 1, backend="triton", sender_assoc=True
        )


@pytest.mark.parametrize("flags", ASSOC)
@pytest.mark.parametrize("submodel", ["decoder", "prior", "encoder"])
def test_triton_backend_in_whole_submodels(flags, submodel):
    """All GraphEFM sites on attention with backend="triton" (the single-edge
    sites keep their fast path): outputs and all gradients equal the default
    backend."""
    # First-party
    from tests import test_attention_sites as sites

    graph = _fixture_value(sites.single_parent_graph)
    config = {"attention_sites": ("all",)}
    config.update({f"attention_{k}": v for k, v in flags.items()})

    def build(**extra):
        if submodel == "decoder":
            return sites.make_decoder(graph, **config, **extra)
        return sites.make_encoder(graph, submodel, **config, **extra)

    def step(net):
        inputs = sites.make_inputs(graph)
        if submodel == "decoder":
            out = sites.run_decoder(net, inputs)
        else:
            dist = net(inputs["grid"], graph_emb=inputs["graph_emb"])
            out = (dist.mean, dist.stddev)
        (out[0].square().mean() + out[1].mean()).backward()
        return out

    default = build()
    fused = build(attention_backend="triton")
    assert any(
        isinstance(m, BipartiteEdgeAttention) and m.backend == "triton"
        and not m.single_edge for m in fused.modules()
    )
    for a, b in zip(step(default), step(fused)):
        torch.testing.assert_close(b, a, **TOL)
    default_params = dict(default.named_parameters())
    for name, param in fused.named_parameters():
        if name.endswith("k_proj.bias") or param.grad is None:
            continue
        torch.testing.assert_close(
            param.grad, default_params[name].grad, **TOL
        )


def _fixture_value(fixture):
    """Call a pytest fixture function directly (pytest >= 8.4 wraps them)"""
    for attr in ("_fixture_function", "__pytest_wrapped__"):
        function = getattr(fixture, attr, None)
        if function is not None:
            return getattr(function, "obj", function)()
    return fixture()


def test_fold_value_without_edge_assoc_is_rejected():
    edge_index = torch.tensor([[0, 1, 2], [0, 0, 1]])
    with pytest.raises(ValueError):
        BipartiteEdgeAttention(
            edge_index, 4, 4, 4, 1, backend="triton", fold_value=True
        )
