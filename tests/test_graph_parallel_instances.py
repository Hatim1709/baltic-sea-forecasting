"""Several graph-parallel instances in one launch: batch parallelism.

An instance is what one GPU was before: it holds one batch and computes the
whole objective of that batch on ``x`` ranks. ``G`` instances hold ``G``
batches. The gate launches ``G * x`` processes and requires, against one
serial model that processes the ``G`` batches one after the other:

* the mean objective and the gradient of the mean objective,
* the parameters and the AdamW state after two updates,
* the validation values of each instance's own batch,
* the random numbers consumed (same generator state as serial).

Default: CPU/Gloo. ``NJORD_INSTANCE_LAYOUTS`` selects the layouts as
``GxX`` pairs, ``NJORD_NWAY_BACKEND=nccl`` runs them on GPUs.
"""

# Standard library
import copy
import os
import tempfile
import time
from datetime import timedelta
from pathlib import Path
from types import MethodType, SimpleNamespace

# Third-party
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

if __package__:
    from . import test_graph_parallel as original
    from . import test_graph_parallel_owner_valid as owner_valid
    from . import test_graph_parallel_validation as validation
else:
    import test_graph_parallel as original
    import test_graph_parallel_owner_valid as owner_valid
    import test_graph_parallel_validation as validation


def _inputs(device, seed):
    torch.manual_seed(seed)
    empty = torch.empty((2, 2, 0, 1), dtype=torch.float64, device=device)
    return (
        torch.randn(2, 2, 6, 2, dtype=torch.float64, device=device),
        torch.randn(2, 2, 6, 2, dtype=torch.float64, device=device),
        torch.randn(2, 2, 6, 1, dtype=torch.float64, device=device),
        empty,
        empty,
        None,
    )


def _check_instances(gp, device, layout, mode, checkpoint):
    torch.manual_seed(813)
    parallel, owners = validation._validation_fixture(device)
    parts = layout.ranks_per_instance
    if parts != 2:
        owners = {
            name: torch.arange(value.numel()) % parts
            for name, value in owners.items()
        }
    parallel.crps_weight = 0.3
    parallel.args.crps_alpha = 0.95
    parallel.register_buffer(
        "per_var_std", torch.tensor([0.7, 1.3], dtype=torch.float64)
    )
    parallel = parallel.to(device)
    if checkpoint:
        parallel.grad_checkpointing = True
        parallel.unroll_ckpt_func = MethodType(
            owner_valid._real_checkpoint_method(), parallel
        )
    reference = copy.deepcopy(parallel)
    logged = {}
    type(reference).log_dict = lambda self, dictionary, **_: logged.setdefault(
        id(self), {}
    ).update(dictionary)
    names = gp.state_names(parallel)
    gp.install_graph_parallel(parallel, owners, group=layout.group, mode=mode)
    if list(parallel.state_dict()) == list(reference.state_dict()):
        raise AssertionError("The install no longer renames the state dict")
    gp.keep_serial_state_format(parallel, names)
    gp.wrap_steps_for_training(parallel, layout)
    expected_optimizer = torch.optim.AdamW(reference.parameters(), lr=0.0007)
    actual_optimizer = torch.optim.AdamW(parallel.parameters(), lr=0.0007)
    label = f"{layout.instances} instances of {parts} ranks, {mode}" + (
        ", checkpointed" if checkpoint else ""
    )

    for step in range(2):
        # Serial: the batches of all instances, one after the other.
        expected_optimizer.zero_grad(set_to_none=True)
        expected_loss, expected_rng, expected_logged = 0.0, None, {}
        for instance in range(layout.instances):
            batch = _inputs(device, 951 + 10 * step + instance)
            torch.manual_seed(1501 + 10 * step + instance)
            expected_loss = expected_loss + reference.training_step(batch)
            if instance == layout.instance:
                expected_rng = torch.get_rng_state()
            for name, value in logged[id(reference)].items():
                expected_logged[name] = (
                    expected_logged.get(name, 0.0)
                    + value.detach() / layout.instances
                )
        expected_loss = expected_loss / layout.instances
        expected_loss.backward()

        # This rank: the batch of its own instance only.
        actual_optimizer.zero_grad(set_to_none=True)
        batch = _inputs(device, 951 + 10 * step + layout.instance)
        torch.manual_seed(1501 + 10 * step + layout.instance)
        with owner_valid._CollectiveCounter() as collectives:
            actual_loss = parallel.training_step(batch)
        if collectives.count:
            raise AssertionError(f"{label}: collective in the forward pass")
        if not torch.equal(torch.get_rng_state(), expected_rng):
            raise AssertionError(f"{label}: other random numbers than serial")
        original._assert_close(
            gp.mean_over_instances(actual_loss, layout),
            expected_loss,
            f"{label}: mean loss, step {step}",
        )
        # What a logger with sync_dist=True forms: the mean over all ranks.
        if set(logged[id(parallel)]) != set(expected_logged):
            raise AssertionError(f"{label}: other logged values than serial")
        for name, value in expected_logged.items():
            original._assert_close(
                gp.sum_over_ranks(logged[id(parallel)][name])
                / (layout.instances * parts),
                value,
                f"{label}: logged {name}, step {step}",
            )
        actual_loss.backward()
        local = [
            None if value.grad is None else value.grad.detach().clone()
            for value in parallel.parameters()
        ]
        gp.reduce_instance_gradients(parallel, layout)
        original._compare_parameters(parallel, reference, label, gradients=True)
        if layout.instances * parts > 1 and step == 0:
            # Negative control: one rank's part alone is not the gradient.
            differs = any(
                part is not None
                and not torch.allclose(part, value.grad, rtol=1e-6, atol=1e-9)
                for part, value in zip(local, parallel.parameters())
            )
            if not differs:
                raise AssertionError(f"{label}: reduction changed nothing")
        expected_optimizer.step()
        actual_optimizer.step()
        original._compare_parameters(parallel, reference, label)
        original._compare_optimizer_state(actual_optimizer, expected_optimizer)

    _check_state_format(parallel, reference, label)

    # Validation of the instance's own batch, reduced within the instance.
    parallel.eval()
    reference.eval()
    reference.trainer = SimpleNamespace(
        is_global_zero=True, sanity_checking=False
    )
    batch = validation._batch(device, 77 + layout.instance)
    torch.manual_seed(2001 + layout.instance)
    expected = validation._serial_step(reference, batch, 0)
    expected_rng = torch.get_rng_state()
    torch.manual_seed(2001 + layout.instance)
    logged.pop(id(parallel), None)
    actual = parallel.validation_step(batch, 0)
    if set(logged.get(id(parallel), {})) != set(actual):
        raise AssertionError(f"{label}: validation values were not logged")
    if not torch.equal(torch.get_rng_state(), expected_rng):
        raise AssertionError(f"{label}: validation drew other random numbers")
    if set(actual) != set(expected):
        raise AssertionError(f"{label}: other validation values than serial")
    for name, value in expected.items():
        original._assert_close(
            actual[name], value, f"{label}: validation value {name}"
        )
    if (
        not actual
        or min(abs(float(value)) for value in expected.values()) < 1e-6
    ):
        raise AssertionError(f"{label}: degenerate validation values")


def _check_state_format(parallel, reference, label):
    """Saved state: the serial names and shapes; loads the serial format."""
    expected = reference.state_dict()
    actual = parallel.state_dict()
    if list(actual) != list(expected):
        raise AssertionError(f"{label}: state dict names differ from serial")
    parameters = {name for name, _ in reference.named_parameters()}
    for name, value in expected.items():
        if actual[name].shape != value.shape:
            raise AssertionError(f"{label}: {name} is not of the whole graph")
        if name in parameters:
            original._assert_close(actual[name], value, f"{label}: {name}")
        elif not torch.equal(actual[name].to(value.device), value):
            raise AssertionError(f"{label}: stored buffer {name} differs")
    # Load a serial state with other weights, then the trained one again.
    other = {
        name: value + 1.0 if name in parameters else value
        for name, value in expected.items()
    }
    result = parallel.load_state_dict(other)
    if result.missing_keys or result.unexpected_keys:
        raise AssertionError(f"{label}: {result}")
    for name, value in parallel.state_dict().items():
        if name in parameters and not torch.equal(value, other[name]):
            raise AssertionError(f"{label}: {name} was not loaded")
    validation._expect(
        RuntimeError, parallel.load_state_dict, {**other, "unknown": other}
    )
    first = next(iter(parameters))
    validation._expect(
        RuntimeError,
        parallel.load_state_dict,
        {name: value for name, value in other.items() if name != first},
    )
    parallel.load_state_dict(expected)


def _worker(rank, instances, parts, rendezvous, backend):
    torch.set_num_threads(1)
    device = torch.device("cpu")
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    dist.init_process_group(
        backend,
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=instances * parts,
        timeout=timedelta(seconds=120),
    )
    try:
        gp = original._load_real_modules()
        layout = gp.create_instances(parts)
        if (layout.instances, layout.instance, layout.local_rank) != (
            instances,
            rank // parts,
            rank % parts,
        ):
            raise AssertionError(f"Unexpected layout {layout}")
        if (layout.group is None) != (instances == 1):
            raise AssertionError("One instance must use the whole launch")
        for mode in ("owner_valid", "sharded"):
            for checkpoint in (False, True):
                _check_instances(gp, device, layout, mode, checkpoint)
    finally:
        dist.destroy_process_group()


LAYOUTS = [
    tuple(int(part) for part in value.split("x"))
    for value in os.environ.get(
        "NJORD_INSTANCE_LAYOUTS", "1x2,2x1,2x2,3x2,2x3"
    ).split(",")
]


@pytest.mark.parametrize("instances,parts", LAYOUTS)
def test_instances_match_serial_mean_over_batches(instances, parts):
    backend = os.environ.get(
        "NJORD_NWAY_BACKEND", os.environ.get("NJORD_TEST_BACKEND", "gloo")
    )
    if backend not in ("gloo", "nccl"):
        raise ValueError("gloo or nccl required")
    ranks = instances * parts
    if backend == "nccl" and (
        not dist.is_nccl_available() or torch.cuda.device_count() < ranks
    ):
        pytest.skip(f"NCCL gate requires {ranks} visible CUDA devices")
    with tempfile.TemporaryDirectory(prefix="njord-instances-") as directory:
        processes = mp.spawn(
            _worker,
            args=(instances, parts, str(Path(directory) / "store"), backend),
            nprocs=ranks,
            join=False,
        )
        deadline = time.monotonic() + 300
        while not processes.join(timeout=1):
            if time.monotonic() > deadline:
                for process in processes.processes:
                    process.terminate()
                for process in processes.processes:
                    process.join(timeout=5)
                raise AssertionError(f"{instances}x{parts} gate timed out")


def test_layout_rejects_ranks_that_do_not_divide():
    gp = original._load_real_modules()
    with pytest.raises(RuntimeError, match="Initialize torch.distributed"):
        gp.create_instances(2)


def _paired_sampler_class():
    """The training sampler, without importing the data module."""
    # Standard library
    import ast

    source = original.ROOT / "neural_lam/weather_dataset.py"
    tree = ast.parse(source.read_text(), filename=str(source))
    node = next(
        node
        for node in tree.body
        if getattr(node, "name", None) == "PairedDistributedSampler"
    )
    namespace = {"torch": torch}
    exec(  # pylint: disable=exec-used
        compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"),
        namespace,
    )
    return namespace["PairedDistributedSampler"]


@pytest.mark.parametrize("instances,parts", [(1, 3), (2, 2), (3, 2), (2, 3)])
@pytest.mark.parametrize("shuffle", [False, True])
def test_ranks_of_an_instance_load_the_same_samples(instances, parts, shuffle):
    sampler_class = _paired_sampler_class()
    dataset = list(range(23))
    per_rank = []
    for rank in range(instances * parts):
        sampler = sampler_class(
            dataset,
            pair_size=parts,
            num_replicas=instances * parts,
            rank=rank,
            shuffle=shuffle,
            seed=5,
        )
        sampler.set_epoch(2)
        per_rank.append(list(sampler))
    for rank, indices in enumerate(per_rank):
        if indices != per_rank[rank - rank % parts]:
            raise AssertionError("Ranks of one instance load other samples")
    firsts = [per_rank[instance * parts] for instance in range(instances)]
    if len({len(indices) for indices in firsts}) != 1:
        raise AssertionError("Instances run a different number of batches")
    if {index for indices in firsts for index in indices} != set(dataset):
        raise AssertionError("The instances do not cover the dataset")
    if instances > 1 and any(a == b for a, b in zip(firsts[0], firsts[1])):
        raise AssertionError("Two instances load the same sample")
