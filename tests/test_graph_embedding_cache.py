"""Tests for --cache_graph_embeddings (utils.NoGradCache in GraphEFM).

The cache may only skip work: every value it returns must be bitwise equal to
recomputing, and it must never be used while gradients are needed.
"""

# Standard library
import types

# Third-party
import pytest
import torch
from torch import nn

# First-party
from neural_lam import utils
from neural_lam.models.graph_efm import GraphEFM


class Counter:
    def __init__(self, layer, x):
        self.calls, self.layer, self.x = 0, layer, x

    def __call__(self):
        self.calls += 1
        return self.layer(self.x)


def test_no_grad_cache_reuses_only_while_nothing_changed():
    torch.manual_seed(0)
    layer, x = nn.Linear(3, 2), torch.randn(4, 3)
    compute = Counter(layer, x)
    cache = utils.NoGradCache()
    tensors = list(layer.parameters()) + [x]

    # With gradients: always computed, nothing kept
    first = cache.get(compute, tensors)
    second = cache.get(compute, tensors)
    assert compute.calls == 2 and first.requires_grad and second.requires_grad

    with torch.no_grad():
        a = cache.get(compute, tensors, extra_key=1)
        b = cache.get(compute, tensors, extra_key=1)
        assert compute.calls == 3 and b is a

        # Another extra key (batch size)
        cache.get(compute, tensors, extra_key=2)
        assert compute.calls == 4

        # In-place weight update, as an optimizer step does
        layer.weight.add_(1.0)
        c = cache.get(compute, tensors, extra_key=2)
        assert compute.calls == 5 and torch.equal(c, layer(x))

        # load_state_dict copies in place as well
        layer.load_state_dict(nn.Linear(3, 2).state_dict())
        d = cache.get(compute, tensors, extra_key=2)
        assert compute.calls == 6 and torch.equal(d, layer(x))

        # Autocast changes the result dtype, so it is part of the key
        with torch.autocast("cpu", dtype=torch.bfloat16):
            e = cache.get(compute, tensors, extra_key=2)
        assert compute.calls == 7 and e.dtype == torch.bfloat16
        f = cache.get(compute, tensors, extra_key=2)
        assert compute.calls == 8 and f.dtype == torch.float32


def test_optimizer_step_invalidates_the_cache():
    torch.manual_seed(0)
    layer, x = nn.Linear(3, 2), torch.randn(4, 3)
    compute = Counter(layer, x)
    cache = utils.NoGradCache()
    opt = torch.optim.AdamW(layer.parameters(), lr=0.1)
    with torch.no_grad():
        before = cache.get(compute, layer.parameters())
    layer(x).square().sum().backward()
    opt.step()
    with torch.no_grad():
        after = cache.get(compute, layer.parameters())
    assert compute.calls == 2
    assert not torch.equal(before, after) and torch.equal(after, layer(x))


def make_graph_model(cache):
    """
    Stand-in with just what GraphEFM.embedd_all needs (hierarchical graph,
    two levels); the GraphEFM methods themselves are bound to it.
    """
    torch.manual_seed(0)
    model = nn.Module()
    d = 8
    model.hierarchical_graph = True
    model.embedd_m2m = True
    model.concat_atmosphere = False
    model.grid_static_features = torch.randn(6, 2)
    model.interior_embedder = utils.make_mlp([3 + 2 + 2, d])
    model.g2m_features = torch.randn(7, 3)
    model.m2g_features = torch.randn(9, 3)
    model.g2m_embedder = utils.make_mlp([3, d])
    model.m2g_embedder = utils.make_mlp([3, d])
    model.mesh_static_features = [torch.randn(4, 2), torch.randn(2, 2)]
    model.m2m_features = [torch.randn(10, 3), torch.randn(4, 3)]
    model.mesh_up_features = [torch.randn(4, 3)]
    model.mesh_down_features = [torch.randn(4, 3)]
    model.mesh_embedders = nn.ModuleList(
        utils.make_mlp([2, d]) for _ in range(2)
    )
    model.m2m_embedders = nn.ModuleList(
        utils.make_mlp([3, d]) for _ in range(2)
    )
    model.mesh_up_embedders = nn.ModuleList([utils.make_mlp([3, d])])
    model.mesh_down_embedders = nn.ModuleList([utils.make_mlp([3, d])])
    model.graph_emb_cache = utils.NoGradCache() if cache else None
    model.expand_to_batch = GraphEFM.expand_to_batch
    model._add_optional_grid_embeddings = lambda emb, *_: emb
    for name in ("embedd_all", "embedd_graph", "graph_embedding_inputs"):
        setattr(model, name, types.MethodType(getattr(GraphEFM, name), model))
    return model


def embed(model, batch_size=2):
    state = torch.randn(batch_size, 6, 3)
    forcing = torch.randn(batch_size, 6, 2)
    return model.embedd_all(state, None, forcing, None, None)


def flat(graph_emb):
    return [
        t
        for v in graph_emb.values()
        for t in (v if isinstance(v, list) else [v])
    ]


def test_graph_embedding_inputs_cover_every_embedder_parameter():
    model = make_graph_model(cache=True)
    inputs = {id(t) for t in model.graph_embedding_inputs()}
    for name in ("g2m_embedder", "m2g_embedder", "mesh_embedders",
                 "m2m_embedders", "mesh_up_embedders", "mesh_down_embedders"):
        for param in getattr(model, name).parameters():
            assert id(param) in inputs, name
    for name in ("g2m_features", "m2g_features", "mesh_static_features",
                 "m2m_features", "mesh_up_features", "mesh_down_features"):
        value = getattr(model, name)
        for t in value if isinstance(value, list) else [value]:
            assert id(t) in inputs, name


@pytest.mark.parametrize("autocast", [False, True])
def test_cached_graph_embedding_is_bitwise_equal(autocast):
    cached, plain = make_graph_model(cache=True), make_graph_model(cache=False)
    calls = []
    original = cached.embedd_graph
    cached.embedd_graph = lambda b: calls.append(b) or original(b)

    with torch.no_grad(), torch.autocast(
        "cpu", dtype=torch.bfloat16, enabled=autocast
    ):
        torch.manual_seed(1)
        results = [embed(cached) for _ in range(3)]
        torch.manual_seed(1)
        expected = [embed(plain) for _ in range(3)]
        assert len(calls) == 1  # computed once for three steps
        for got, want in zip(results, expected):
            for a, b in zip(got[:2], want[:2]):
                assert torch.equal(a, b)
            for a, b in zip(flat(got[2]), flat(want[2])):
                assert torch.equal(a, b)

        # Changing the returned dict or lists does not reach the cache
        results[0][2]["mesh"][0] = None
        results[0][2]["g2m"] = None
        again = embed(cached)[2]
        assert again["mesh"][0] is not None and again["g2m"] is not None

        # A weight update (as by the optimizer) forces a recomputation
        for model in (cached, plain):
            model.m2m_embedders[0][0].weight.add_(0.5)
        after = embed(cached)[2]
        assert len(calls) == 2
        for a, b in zip(flat(after), flat(embed(plain)[2])):
            assert torch.equal(a, b)


def test_cache_is_not_used_with_gradients():
    model = make_graph_model(cache=True)
    calls = []
    original = model.embedd_graph
    model.embedd_graph = lambda b: calls.append(b) or original(b)
    for _ in range(2):
        graph_emb = embed(model)[2]
        sum(t.sum() for t in flat(graph_emb)).backward()
    assert len(calls) == 2
    assert all(p.grad is not None for p in model.g2m_embedder.parameters())
