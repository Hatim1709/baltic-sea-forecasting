"""``--ckpt_policy auto`` (neural_lam/auto_checkpoint.py).

On the CPU: the count of stored memory against the tensors autograd really
stores, the order of the policies on the real GraphEFM objective, the choice
on known measured peaks, agreement of the ranks, and that counting leaves the
model and the random state alone. On a GPU also the prediction against the
measured peak of every policy.
"""

# Standard library
import copy
import importlib
import tempfile
from pathlib import Path

# Third-party
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

if __package__:
    # Local
    from . import test_graph_parallel as original
else:
    # Third-party
    import test_graph_parallel as original

GIB = 2**30


def _modules():
    original._load_real_modules()
    return (
        importlib.import_module("neural_lam.auto_checkpoint"),
        importlib.import_module("neural_lam.checkpointing"),
    )


def _model_and_batch(steps, device="cpu"):
    torch.manual_seed(812)
    model, owners = original._graph_efm_fixture(torch.device(device))
    model.supports_latent_split = True
    empty = torch.empty(
        (2, steps, 0, 1), dtype=torch.float64, device=device
    )
    batch = (
        torch.randn(2, 2, 6, 2, dtype=torch.float64, device=device),
        torch.randn(2, steps, 6, 2, dtype=torch.float64, device=device),
        torch.randn(2, steps, 6, 1, dtype=torch.float64, device=device),
        empty,
        empty,
        None,
    )
    return model.train(), owners, batch


# ---------------------------------------------------------------- the count
def test_count_equals_the_tensors_autograd_stores():
    auto, _ = _modules()
    torch.manual_seed(0)
    layers = torch.nn.Sequential(
        torch.nn.Linear(5, 40), torch.nn.Tanh(), torch.nn.Linear(40, 40)
    )
    data = torch.randn(30, 5)
    kept = {}

    def pack(tensor):
        kept[tensor.untyped_storage()._cdata] = tensor
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        loss = layers(data).square().sum()
    known = {t.untyped_storage()._cdata for t in [*layers.parameters(), data]}
    expected = sum(
        tensor.untyped_storage().nbytes()
        for address, tensor in kept.items()
        if address not in known
    )
    del loss
    with auto.StoredMemory([*layers.parameters(), data]) as counter:
        layers(data).square().sum()
    assert counter.peak == expected > 0


def test_checkpointed_blocks_count_what_their_recomputation_stores():
    """Two blocks with one stored tensor each: the peak holds the input of
    the second block and its inside, never both insides."""
    auto, checkpointing = _modules()
    size = 1000 * 8

    def block(x):
        # Every intermediate is stored once, by exp (its result)
        return x.exp().exp().exp().sum(1, keepdim=True).expand(10, 100) * 1.0

    start = torch.ones(10, 100, dtype=torch.float64, requires_grad=True)
    with auto.StoredMemory([start]) as counter:
        middle = checkpointing.run_checkpointed(block, start)
        checkpointing.run_checkpointed(block, middle).sum()
    assert checkpointing.memory_counter is None
    assert counter.peak == size + 3 * size  # middle + the second's inside
    with auto.StoredMemory([start]) as plain:
        block(block(start)).sum()
    assert plain.peak == 6 * size


def test_nested_blocks_and_freed_tensors():
    auto, checkpointing = _modules()
    start = torch.ones(1000, dtype=torch.float64, requires_grad=True)
    size = 8000

    def inner(x):
        return x.exp().exp()  # stores 2

    def outer(x):
        x = checkpointing.run_checkpointed(inner, x)
        return checkpointing.run_checkpointed(inner, x)

    with auto.StoredMemory([start]) as counter:
        checkpointing.run_step_block(outer, start).sum()
    # Input excluded; inside: input of the second inner block + its inside
    assert counter.peak == size + 2 * size
    # Nothing is kept, so storage addresses are reused; each counts anew
    with auto.StoredMemory([start]) as counter:
        x = start
        for _ in range(50):
            x = x.exp()
    assert counter.peak == 50 * size


@pytest.mark.parametrize("steps", [1, 2, 6])
def test_graph_efm_policies_from_most_to_least_memory(steps):
    auto, checkpointing = _modules()
    model, _, batch = _model_and_batch(steps)
    stored = auto.count_stored(
        model, lambda: model.training_step(batch), steps, batch[:3]
    )
    assert list(stored) == auto.candidates(steps)
    off, smallest = stored[("off", -1)], stored[("latent+internal", -1)]
    internal = stored[("internal", -1)]
    assert off > internal > smallest > 0
    assert model.ckpt_policy == "latent+internal"
    if steps == 6:
        # The reason to try it before "internal" for long rollouts
        assert stored[("unroll", 5)] < internal


def test_step_level_memory_does_not_grow_with_the_rollout():
    auto, _ = _modules()
    peaks = {}
    for steps in (3, 6):
        model, _, batch = _model_and_batch(steps)
        peaks[steps] = auto.count_stored(
            model, lambda: model.training_step(batch), steps, batch[:3]
        )
    long, short = peaks[6], peaks[3]
    assert long[("unroll", 5)] < 1.2 * short[("unroll", 2)]
    assert long[("internal", -1)] > 1.8 * short[("internal", -1)]
    assert long[("off", -1)] > 1.8 * short[("off", -1)]


# --------------------------------------------------------------- the choice
def test_candidates():
    auto, _ = _modules()
    assert [p for p, _ in auto.candidates(1)] == [
        "off",
        "internal",
        "latent+internal",
    ]
    assert auto.candidates(2) == auto.candidates(1)
    assert auto.candidates(6)[1] == ("unroll", 5)
    assert auto.candidates(1, latent_split=False)[-1][0] == "unroll+internal"


@pytest.mark.parametrize(
    "peaks, expected",
    [
        # Measured peaks in GiB, compiled layers, on an A100 with 79.25 GiB:
        # 1 degree, hidden_dim 1024, one GPU, 2 forecast steps
        ({"off": 22.7, "internal": 11.4, "latent+internal": 7.9}, "off"),
        # ... 6 forecast steps
        (
            {
                "off": 61.0,
                "unroll": 13.3,
                "internal": 25.9,
                "latent+internal": 8.0,
            },
            "off",
        ),
        # 0.25 degree, hidden_dim 2048, 4 GPUs ("off" was not run: twice
        # "internal", as at 1 degree)
        (
            {"off": 115.0, "internal": 57.9, "latent+internal": 38.7},
            "internal",
        ),
        # 0.25 degree, hidden_dim 3072, 4 GPUs ("internal" ran out of memory)
        (
            {"off": 180.0, "internal": 90.0, "latent+internal": 62.0},
            "latent+internal",
        ),
    ],
)
def test_choice_for_measured_peaks(peaks, expected):
    auto, _ = _modules()
    peaks = {name: value * GIB for name, value in peaks.items()}
    chosen, fits = auto.fastest_fitting(peaks, 79.25 * GIB, 1.25)
    assert chosen == expected and fits


def test_choice_when_nothing_fits_is_the_smallest():
    auto, _ = _modules()
    peaks = {"off": 3.0, "internal": 2.0, "latent+internal": 1.1}
    assert auto.fastest_fitting(peaks, 1.0, 1.0) == ("latent+internal", False)
    # the margin for the allocator decides
    assert auto.fastest_fitting(peaks, 2.2, 1.0) == ("internal", True)
    assert auto.fastest_fitting(peaks, 2.2, 1.25) == ("latent+internal", True)


def test_allocator_margin_follows_the_allocator_setting(monkeypatch):
    auto, _ = _modules()
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    assert auto.reserved_per_allocated() == 1.25
    monkeypatch.setenv(
        "PYTORCH_CUDA_ALLOC_CONF",
        "max_split_size_mb:512,expandable_segments:True",
    )
    assert auto.reserved_per_allocated() == 1.10


def test_state_the_first_update_will_allocate():
    auto, _ = _modules()
    sharded = importlib.import_module("neural_lam.sharded_adamw")
    layer = torch.nn.Linear(10, 10, bias=False)  # 400 bytes
    optimizer = torch.optim.AdamW(layer.parameters())
    assert auto._missing_optimizer_state(None) == 0
    assert auto._missing_optimizer_state(optimizer) == 800
    zero1 = sharded.ShardedAdamW(layer.parameters())
    assert auto._missing_optimizer_state(zero1) == 800
    for value in (optimizer, zero1):
        layer(torch.ones(1, 10)).sum().backward()
        value.step()
        assert auto._missing_optimizer_state(value) == 0


# ------------------------------------------------------ nothing else changes
def test_on_the_cpu_nothing_is_checkpointed():
    auto, checkpointing = _modules()
    model, _, batch = _model_and_batch(2)
    original.set_policy(model, "auto")
    assert model.ckpt_latent and model.grad_checkpointing
    record = auto.select_policy(
        model, lambda: model.training_step(batch), ar_steps=2
    )
    assert record["ckpt_policy"] == model.ckpt_policy == "off"
    assert model.ckpt_policy_requested == "auto"
    assert not model.grad_checkpointing
    assert checkpointing.get_counts()["layer_calls"] == 0


def test_counting_leaves_weights_random_state_and_logger_alone():
    auto, _ = _modules()
    model, _, batch = _model_and_batch(2)
    before = copy.deepcopy(model.state_dict())
    logged = []
    model.log_dict = lambda *args, **kwargs: logged.append(args)
    torch.manual_seed(5)
    state = torch.get_rng_state()
    with (
        auto._unchanged_random_state(torch.device("cpu")),
        auto._without_logging(model),
    ):
        auto.count_stored(model, lambda: model.training_step(batch), 2)
        assert not torch.equal(torch.get_rng_state(), state)
    assert torch.equal(torch.get_rng_state(), state)
    assert not logged
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])
    assert all(p.grad is None for p in model.parameters())
    # The logger is back, on the instance and on the class
    model.training_step(batch)
    assert logged
    assert "log" not in vars(type(model))


def _worker(rank, parts, rendezvous, backend):
    torch.set_num_threads(1)
    device = torch.device("cpu")
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    dist.init_process_group(
        backend,
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=parts,
    )
    try:
        gp = original._load_real_modules()
        auto, _ = _modules()
        # Rank 1 has less room: all ranks must see its limit and take the
        # largest prediction of either
        values = auto._largest([-10.0 + rank, 3.0 - rank], device)
        if values != [-9.0, 3.0]:
            raise AssertionError(f"rank {rank}: {values}")
        # Counting on the installed runtime: halo exchanges pair up on all
        # ranks, and the wrapped step stays silent
        model, owners, batch = _model_and_batch(3, device)
        model.halo_cache = True
        owners = {
            name: torch.arange(value.numel()) % parts
            for name, value in owners.items()
        }
        logged = []
        type(model).log_dict = lambda self, *args, **kwargs: logged.append(1)
        layout = gp.create_instances(parts)
        gp.install_graph_parallel(model, owners)
        gp.wrap_steps_for_training(model, layout)
        with auto._without_logging(model):
            stored = auto.count_stored(
                model, lambda: model.training_step(batch), 3
            )
        if logged:
            raise AssertionError("The counting passes logged values")
        if not stored[("off", -1)] > stored[("latent+internal", -1)] > 0:
            raise AssertionError(f"rank {rank}: {stored}")
        record = auto.select_policy(
            model, lambda: model.training_step(batch), ar_steps=3
        )
        everyone = [None] * parts
        dist.all_gather_object(everyone, record)
        if any(other != everyone[0] for other in everyone):
            raise AssertionError(f"Ranks chose differently: {everyone}")
        # and a real update still works
        model.training_step(batch).backward()
        gp.sum_parameter_gradients(model)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "backend",
    [
        "gloo",
        pytest.param(
            "nccl",
            marks=pytest.mark.skipif(
                torch.cuda.device_count() < 2, reason="needs 2 GPUs"
            ),
        ),
    ],
)
def test_ranks_choose_alike_on_the_graph_parallel_model(backend):
    with tempfile.TemporaryDirectory(prefix="njord-auto-") as directory:
        mp.spawn(
            _worker, args=(2, str(Path(directory) / "store"), backend), nprocs=2
        )


# --------------------------------------------------------------- on a GPU
def _predict_and_measure(_, steps, compiled):
    """A stack of layers large enough that memory is dominated by it."""
    # First-party
    from neural_lam import auto_checkpoint as auto
    from neural_lam.compile_layers import compile_layers
    from neural_lam.interaction_net import InteractionNet
    from neural_lam.models.ar_model import ARModel

    class Rollout(torch.nn.Module):
        supports_latent_split = False
        ckpt_unroll_steps = -1
        _policy_in_use = ARModel._policy_in_use
        update_checkpointing = ARModel.update_checkpointing
        step_checkpoint_active = ARModel.step_checkpoint_active
        run_step_block = ARModel.run_step_block
        unroll_ckpt_func = ARModel.unroll_ckpt_func

        def __init__(self):
            super().__init__()
            nodes = torch.arange(20000)
            edges = torch.cat(
                [
                    torch.stack((nodes, (nodes + shift) % 20000))
                    for shift in range(1, 8)
                ],
                dim=1,
            )
            self.layers = torch.nn.ModuleList(
                InteractionNet(edges, 128) for _ in range(4)
            )
            self.register_buffer("edges", torch.randn(1, 140000, 128))

        def step(self, x):
            edges = self.edges
            for layer in self.layers:
                x, edges = layer(x, x, edges)
            return x

        def loss(self, x):
            for step in range(steps):
                x = self.unroll_ckpt_func(self.step, x, step=step)
            return x.square().mean()

    model = Rollout().cuda().train()
    if compiled:
        compile_layers(model)
    data = torch.randn(1, 20000, 128, device="cuda")
    optimizer = torch.optim.AdamW(model.parameters())
    peaks = auto.predict_peaks(
        model, lambda: model.loss(data), steps, optimizer, (data,)
    )
    for (policy, unroll_steps), predicted in peaks.items():
        auto._apply(model, policy, unroll_steps, steps)
        for _ in range(2):
            torch.cuda.reset_peak_memory_stats()
            model.loss(data).backward()
            optimizer.step()
            optimizer.zero_grad()
        measured = torch.cuda.max_memory_allocated()
        assert predicted == pytest.approx(measured, rel=0.15), policy


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("steps", [2, 4])
def test_prediction_against_the_measured_peak(steps, compiled):
    # In a process of its own: the tests above load a reduced neural_lam.utils,
    # with which the real ARModel cannot be imported
    mp.spawn(_predict_and_measure, args=(steps, compiled), nprocs=1)
