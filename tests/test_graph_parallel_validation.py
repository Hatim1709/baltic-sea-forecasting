"""Correctness gates for validation in owner-valid and sharded execution.

``graph_parallel.validation_step`` runs the model's own ``validation_step``
(forecast with the latent drawn from the prior, ensemble forecast, losses and
metrics) on the rows of each rank. These gates compare it in float64 against
the unmodified serial step of ARModel/GraphEFM:

* every logged value and every stored metric tensor, on every rank;
* the summary over several batches;
* the random number generator state after the step, which shows that the
  ranks drew exactly the numbers the serial model drew;
* one all-reduce per validation step;
* a negative control: without the mask sum of the whole grid the per-rank
  values do not add up to the serial value, so the comparison can fail;
* training after validation is unchanged;
* the training objective with the CRPS term (two trajectories sampled from
  the prior, almost fair CRPS, masked grid mean): summed loss, summed CRPS
  term, input and parameter gradients and AdamW state equal the serial
  model, with and without the real autoregressive checkpoint, and the
  forward pass issues no collective.

The loss mask has a different sum for every variable and rows of unequal
weight, so a mean taken per rank is wrong for every partition.

Default: CPU/Gloo. Set NJORD_NWAY_BACKEND=nccl and NJORD_NWAY_COUNTS=1,2,3,4
on an allocation with enough visible GPUs for the CUDA/NCCL version.
"""

import ast
import copy
import os
import sys
import tempfile
import time
from datetime import timedelta
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

if __package__:
    from . import test_graph_parallel as original
    from . import test_graph_parallel_owner_valid as owner_valid
else:
    import test_graph_parallel as original
    import test_graph_parallel_owner_valid as owner_valid

ENSEMBLE_SIZE = 3
MASK = [[1.0, 1.0], [1.0, 0.0], [0.0, 2.0], [1.0, 1.0], [3.0, 1.0], [0.0, 1.0]]


def _validation_fixture(device):
    """The GraphEFM fixture with the real ARModel evaluation methods."""
    model, owners = original._graph_efm_fixture(device)
    metrics = sys.modules["neural_lam.metrics"]
    if type(model).validation_step.__globals__["metrics"] is not metrics:
        raise AssertionError("The model uses another metrics module")
    source = original.ROOT / "neural_lam/models/ar_model.py"
    tree = ast.parse(source.read_text(), filename=str(source))
    ar_class = next(
        node for node in tree.body if getattr(node, "name", None) == "ARModel"
    )
    names = {"unroll_prediction", "common_step", "validation_step"}
    methods = [
        node for node in ar_class.body if getattr(node, "name", None) in names
    ]
    if {node.name for node in methods} != names:
        raise AssertionError("ARModel evaluation methods changed")
    namespace = {"torch": torch, "metrics": metrics}
    exec(  # pylint: disable=exec-used
        compile(ast.Module(body=methods, type_ignores=[]), str(source), "exec"),
        namespace,
    )
    base = type(model).__mro__[1]
    for name in names:
        setattr(base, name, namespace[name])
    model.args = SimpleNamespace(val_steps_to_log=[1, 2, 3])
    model.val_metrics = {"mse": [], "spread_squared": [], "ens_mse": []}
    model.ensemble_size = ENSEMBLE_SIZE
    model.n_example_pred = 0
    model.loss_mask.copy_(torch.tensor(MASK, dtype=torch.float64))
    return model, owners


def _batch(device, seed):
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


def _serial_step(reference, batch, batch_idx):
    logged = {}
    reference.log_dict = lambda dictionary, **_: logged.update(dictionary)
    with torch.no_grad():
        reference.validation_step(batch, batch_idx)
    return logged


def _expect(error, function, *args):
    try:
        function(*args)
    except error:
        return
    raise AssertionError(f"{function.__name__} must raise {error.__name__}")


def _check_validation(gp, device, mode):
    torch.manual_seed(812)
    parallel, owners = _validation_fixture(device)
    parts = dist.get_world_size()
    if parts != 2:
        owners = {
            name: torch.arange(value.numel()) % parts
            for name, value in owners.items()
        }
    reference = copy.deepcopy(parallel)
    reference.trainer = SimpleNamespace(
        is_global_zero=True, sanity_checking=False
    )
    batch = _batch(device, 901)
    _expect(ValueError, gp.validation_step, parallel.eval(), batch)
    gp.install_graph_parallel(parallel, owners, mode=mode)
    _expect(ValueError, gp.validation_step, parallel.train(), batch)
    parallel.eval()
    reference.eval()
    parallel.sample_obs_noise = True
    _expect(NotImplementedError, gp.validation_step, parallel, batch)
    parallel.sample_obs_noise = False
    if any(parallel.val_metrics.values()):
        raise AssertionError("A rejected call stored metrics")

    expected_keys = {"val_mean_loss", "val_loss_unroll1", "val_loss_unroll2"}
    for step in range(3):
        batch = _batch(device, 901 + step)
        torch.manual_seed(1301 + step)
        expected = _serial_step(reference, batch, step)
        expected_rng = torch.get_rng_state()
        if set(expected) != expected_keys:
            raise AssertionError(f"Serial step logged {sorted(expected)}")
        torch.manual_seed(1301 + step)
        with owner_valid._CollectiveCounter() as collectives:
            actual = gp.validation_step(parallel, batch, step)
        if collectives.count != 1:
            raise AssertionError(
                f"Expected one all-reduce, got {collectives.count}"
            )
        if not torch.equal(torch.get_rng_state(), expected_rng):
            raise AssertionError("Ranks drew other random numbers than serial")
        if set(actual) != expected_keys:
            raise AssertionError(f"Parallel step logged {sorted(actual)}")
        for name, value in expected.items():
            original._assert_close(
                actual[name], value, f"{mode} {name}, batch {step}"
            )
        for name, values in reference.val_metrics.items():
            if (
                len(parallel.val_metrics[name]) != len(values)
                or len(values) != step + 1
            ):
                raise AssertionError(f"{name}: wrong number of stored entries")
            if values[-1].shape != (2, 2, 2) or not values[-1].abs().sum():
                raise AssertionError(f"{name}: degenerate serial metric")
            original._assert_close(
                parallel.val_metrics[name][-1],
                values[-1],
                f"{mode} stored {name}, batch {step}",
            )

    if parts > 1:
        # Negative control: the model's step without the mask sum of the
        # whole grid gives per-rank means, which do not add up.
        torch.manual_seed(1301)
        control_batch = _batch(device, 901)
        if mode == "sharded":
            control_batch = gp.shard_batch(parallel, control_batch)
        control = _serial_step(parallel, control_batch, 0)
        del parallel.log_dict
        wrong = gp.sum_over_ranks(control["val_mean_loss"])
        for values in parallel.val_metrics.values():
            del values[3:]
        torch.manual_seed(1301)
        right = _serial_step(copy.deepcopy(reference), _batch(device, 901), 0)
        if torch.allclose(wrong, right["val_mean_loss"], rtol=1e-6, atol=0):
            raise AssertionError("The negative control did not differ")

    summary = gp.validation_summary(parallel)
    if any(parallel.val_metrics.values()):
        raise AssertionError("The summary did not empty the metric lists")
    for name, values in reference.val_metrics.items():
        original._assert_close(
            summary[name],
            torch.cat(values, dim=0).mean(dim=0),
            f"{mode} summary {name}",
        )

    # Training after validation: the partial objective still adds up.
    del reference.log_dict
    parallel.train()
    reference.train()
    batch = _batch(device, 977)
    torch.manual_seed(1401)
    expected_loss = reference.training_step(batch)
    torch.manual_seed(1401)
    if mode == "sharded":
        batch = gp.shard_batch(parallel, batch)
    actual_loss = parallel.training_step(batch)
    original._assert_close(
        gp.sum_over_ranks(actual_loss),
        expected_loss.detach(),
        f"{mode} objective after validation",
    )


def _check_crps(gp, device, mode, checkpoint):
    """ELBO plus CRPS term: loss, gradients and AdamW updates equal serial."""
    torch.manual_seed(813)
    parallel, owners = _validation_fixture(device)
    parts = dist.get_world_size()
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
    gp.install_graph_parallel(parallel, owners, mode=mode)
    expected_optimizer = torch.optim.AdamW(reference.parameters(), lr=0.0007)
    actual_optimizer = torch.optim.AdamW(parallel.parameters(), lr=0.0007)
    label = f"{mode} CRPS objective" + (", checkpointed" if checkpoint else "")

    for step in range(2):
        torch.manual_seed(951 + step)
        actual_inputs = [
            original._leaf((2, 2, 6, 2), device),
            original._leaf((2, 2, 6, 2), device),
            original._leaf((2, 2, 6, 1), device),
        ]
        expected_inputs = [
            value.detach().clone().requires_grad_() for value in actual_inputs
        ]
        empty = torch.empty((2, 2, 0, 1), dtype=torch.float64, device=device)
        expected_optimizer.zero_grad(set_to_none=True)
        actual_optimizer.zero_grad(set_to_none=True)
        torch.manual_seed(1501 + step)
        expected_loss = reference.training_step(
            (*expected_inputs, empty, empty, None)
        )
        expected_rng = torch.get_rng_state()
        torch.manual_seed(1501 + step)
        actual_batch = (*actual_inputs, empty, empty, None)
        if mode == "sharded":
            actual_batch = gp.shard_batch(parallel, actual_batch)
        with owner_valid._CollectiveCounter() as collectives:
            actual_loss = parallel.training_step(actual_batch)
        if collectives.count:
            raise AssertionError(f"{label}: collective in the forward pass")
        if not torch.equal(torch.get_rng_state(), expected_rng):
            raise AssertionError(f"{label}: other random numbers than serial")
        serial_term = logged[id(reference)]["crps_loss"].detach()
        if not serial_term.abs() > 1e-3:
            raise AssertionError("The serial CRPS term is degenerate")
        original._assert_close(
            gp.sum_over_ranks(logged[id(parallel)]["crps_loss"]),
            serial_term,
            f"{label}: summed CRPS term, step {step}",
        )
        original._assert_close(
            gp.sum_over_ranks(actual_loss),
            expected_loss,
            f"{label}: summed loss, step {step}",
        )
        expected_loss.backward()
        actual_loss.backward()
        gp.sum_parameter_gradients(parallel)
        for index, (actual, expected) in enumerate(
            zip(actual_inputs, expected_inputs)
        ):
            original._compare_input_gradients(
                actual, expected, f"{label}: input {index}"
            )
        original._compare_parameters(parallel, reference, label, gradients=True)
        expected_optimizer.step()
        actual_optimizer.step()
        original._compare_parameters(parallel, reference, label)
        original._compare_optimizer_state(actual_optimizer, expected_optimizer)


def _worker(rank, parts, rendezvous, backend):
    torch.set_num_threads(1)
    device = torch.device("cpu")
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    elif backend == "filetest":
        helper = original._source_module(
            "validation_file_transport",
            original.ROOT / "tests/graph_parallel_file_backend.py",
        )
        helper.register_file_test_backend()
    dist.init_process_group(
        backend,
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=parts,
        timeout=timedelta(seconds=120),
    )
    try:
        gp = original._load_real_modules()
        for mode in ("owner_valid", "sharded"):
            _check_validation(gp, device, mode)
            _check_crps(gp, device, mode, checkpoint=False)
            _check_crps(gp, device, mode, checkpoint=True)
    finally:
        dist.destroy_process_group()


COUNTS = [
    int(value)
    for value in os.environ.get("NJORD_NWAY_COUNTS", "1,2,3,4").split(",")
]


@pytest.mark.parametrize("parts", COUNTS)
def test_validation_matches_serial_step(parts):
    backend = os.environ.get(
        "NJORD_NWAY_BACKEND", os.environ.get("NJORD_TEST_BACKEND", "gloo")
    )
    if parts < 1 or backend not in ("gloo", "nccl", "filetest"):
        raise ValueError("Positive rank count and gloo/nccl/filetest required")
    if backend == "nccl" and (
        not dist.is_nccl_available() or torch.cuda.device_count() < parts
    ):
        pytest.fail(f"NCCL gate requires {parts} visible CUDA devices")
    with tempfile.TemporaryDirectory(prefix="njord-validation-") as directory:
        processes = mp.spawn(
            _worker,
            args=(parts, str(Path(directory) / "store"), backend),
            nprocs=parts,
            join=False,
        )
        deadline = time.monotonic() + 300
        while not processes.join(timeout=1):
            if time.monotonic() > deadline:
                for process in processes.processes:
                    process.terminate()
                for process in processes.processes:
                    process.join(timeout=5)
                raise AssertionError(
                    f"{parts}-rank {backend} validation gate timed out"
                )


def test_grid_mean_with_the_mask_sum_of_the_whole_grid():
    """Parts of a grid mean add up, and the setting does not leak."""
    original._load_real_modules()
    metrics = original._source_module(
        "neural_lam.metrics", original.ROOT / "neural_lam/metrics.py"
    )
    torch.manual_seed(5)
    mask = torch.tensor(MASK, dtype=torch.float64)
    prediction = torch.randn(3, 6, 2, dtype=torch.float64)
    target = torch.randn(3, 6, 2, dtype=torch.float64)
    expected = metrics.mse(prediction, target, mask=mask, sum_vars=False)
    rows = [torch.tensor([0, 3, 4]), torch.tensor([1, 2, 5])]
    with metrics.grid_mask_total(mask.sum(dim=0)):
        parts = [
            metrics.mse(
                prediction[:, ids],
                target[:, ids],
                mask=mask[ids],
                sum_vars=False,
            )
            for ids in rows
        ]
    torch.testing.assert_close(sum(parts), expected, rtol=1e-12, atol=0)
    try:
        with metrics.grid_mask_total(mask.sum(dim=0)):
            raise KeyError
    except KeyError:
        pass
    torch.testing.assert_close(
        metrics.mse(prediction, target, mask=mask, sum_vars=False),
        expected,
        rtol=0,
        atol=0,
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "--noconftest", "-q"]))
