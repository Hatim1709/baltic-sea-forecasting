"""ShardedAdamW (ZeRO-1) against the replicated AdamW of today's runtime.

Reference: on every rank the gradient summed over all ranks, scaled by
``gradient_scale`` (what ``sum_parameter_gradients`` forms), then
``torch.optim.AdamW``. ``ShardedAdamW`` gets each rank's own gradient only and
must give the same weights after every update, the same (gathered) state, and
a checkpoint in the format of ``torch.optim.AdamW`` that loads with another
number of ranks.

With two ranks the sum of two numbers does not depend on the order of the
reduction, so the weights and the state must be **bit-identical** to the
reference. With 3 and 4 ranks the reduce-scatter may add in another order
than the reference; there they must agree to float64 rounding.

The parameters are float64, in two param groups with different
hyperparameters, in buckets of 20 elements, so tensors are cut between
ranks and buckets are padded. One parameter receives no gradient on any rank
in two of the three updates and a gradient on rank 0 only in the other; one
receives none in the second update.

CPU/Gloo by default; ``NJORD_TEST_BACKEND=nccl`` runs the distributed
cases with NCCL, one GPU per rank (both optimizers on the GPU). The Lightning
case always runs on the CPU, with a DDP-like strategy without DDP.
"""

# Standard library
import copy
import faulthandler
import importlib.util
import os
import sys
import traceback
import tempfile
import time
from datetime import timedelta
from pathlib import Path

# Third-party
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import pytorch_lightning as pl
from pytorch_lightning.strategies import DDPStrategy

ROOT = Path(__file__).resolve().parents[1]
SHAPES = [[(7, 5), (7,), (3, 7), (4,)], [(11,), (2, 3)]]
OPTIONS = dict(lr=0.01, betas=(0.9, 0.95), weight_decay=0.1)
GROUP_OPTIONS = [{}, dict(lr=0.003, weight_decay=0.0, betas=(0.8, 0.9))]
BUCKET_BYTES = 20 * 8  # 20 float64 elements
SCALE = 0.5
STEPS = 3
RTOL, ATOL = 1e-12, 1e-15
BACKEND = os.environ.get("NJORD_TEST_BACKEND", "gloo")
LAUNCH_SECONDS = 180  # per launch of spawned ranks
DEVICE = torch.device("cpu")  # set per rank by _worker


def _module():
    spec = importlib.util.spec_from_file_location(
        "sharded_adamw", ROOT / "neural_lam/sharded_adamw.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _parameters(seed=5):
    generator = torch.Generator().manual_seed(seed)
    return [
        [
            torch.nn.Parameter(
                torch.randn(shape, generator=generator, dtype=torch.float64).to(
                    DEVICE
                )
            )
            for shape in shapes
        ]
        for shapes in SHAPES
    ]


def _groups(parameters):
    return [
        dict(params=params, **options)
        for params, options in zip(parameters, GROUP_OPTIONS)
    ]


def _local_gradient(step, rank, group, index):
    """Gradient of one rank, or None where the rank has none."""
    if (group, index) == (0, 3) and not (step == 1 and rank == 0):
        return None
    if (group, index) == (1, 1) and step == 1:
        return None
    generator = torch.Generator().manual_seed(
        10000 * step + 100 * rank + 10 * group + index
    )
    return torch.randn(
        SHAPES[group][index], generator=generator, dtype=torch.float64
    ).to(DEVICE)


def _summed_gradient(step, world, group, index, scale):
    parts = [_local_gradient(step, r, group, index) for r in range(world)]
    if all(part is None for part in parts):
        return None
    total = torch.zeros(SHAPES[group][index], dtype=torch.float64, device=DEVICE)
    for part in parts:
        if part is not None:
            total = total + part
    return total * scale


def _set_local(parameters, step, rank):
    for group, params in enumerate(parameters):
        for index, parameter in enumerate(params):
            parameter.grad = _local_gradient(step, rank, group, index)


def _set_summed(parameters, step, world, scale):
    for group, params in enumerate(parameters):
        for index, parameter in enumerate(params):
            parameter.grad = _summed_gradient(step, world, group, index, scale)


def _same(actual, expected, exact, label):
    if exact:
        if not torch.equal(actual, expected):
            difference = (actual - expected).abs().max().item()
            raise AssertionError(f"{label}: not bit-identical ({difference})")
    else:
        torch.testing.assert_close(
            actual, expected, rtol=RTOL, atol=ATOL, msg=label
        )


def _compare_weights(actual, expected, exact, label):
    for group, (left, right) in enumerate(zip(actual, expected)):
        for index, (a, b) in enumerate(zip(left, right)):
            _same(a.detach(), b.detach(), exact, f"{label} weight {group}.{index}")


def _compare_state_dicts(actual, expected, exact, label):
    if actual["param_groups"] != expected["param_groups"]:
        raise AssertionError(
            f"{label}: param groups {actual['param_groups']} != "
            f"{expected['param_groups']}"
        )
    if set(actual["state"]) != set(expected["state"]):
        raise AssertionError(
            f"{label}: state of {sorted(actual['state'])}, expected "
            f"{sorted(expected['state'])}"
        )
    for index, values in expected["state"].items():
        if list(actual["state"][index]) != list(values):
            raise AssertionError(f"{label}: keys of state {index}")
        for name, value in values.items():
            got = actual["state"][index][name]
            if name == "step":
                if not torch.equal(got, value) or got.dtype != value.dtype:
                    raise AssertionError(f"{label}: step of {index}")
                continue
            if got.shape != value.shape:
                raise AssertionError(f"{label}: shape of {name} of {index}")
            _same(got.cpu(), value.cpu(), exact, f"{label} {name} of {index}")


def _flat(parameters):
    return [parameter for params in parameters for parameter in params]


def _run(sharded_module, world, rank, clip, steps=range(STEPS)):
    """Both optimizers on this rank; returns them and their weights."""
    expected_weights = _parameters()
    actual_weights = _parameters()
    expected = torch.optim.AdamW(_groups(expected_weights), **OPTIONS)
    actual = sharded_module.ShardedAdamW(
        _groups(actual_weights),
        **OPTIONS,
        gradient_scale=SCALE,
        max_grad_norm=clip,
        bucket_bytes=BUCKET_BYTES,
    )
    exact = world <= 2 and clip is None
    for step in steps:
        _set_summed(expected_weights, step, world, SCALE)
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(_flat(expected_weights), clip)
        expected.step()
        _set_local(actual_weights, step, rank)
        actual.step()
        _compare_weights(actual_weights, expected_weights, exact, f"step {step}")
        if any(p.grad is not None for p in _flat(actual_weights)):
            raise AssertionError("A rank kept a gradient after the step")
    return expected, actual, expected_weights, actual_weights, exact


def _worker(rank, world, rendezvous, scenario, directory):
    global DEVICE
    # A rank still running shortly before _launch gives up prints its stack
    faulthandler.dump_traceback_later(LAUNCH_SECONDS - 30, exit=False)
    torch.set_num_threads(1)
    if BACKEND == "nccl":
        torch.cuda.set_device(rank)
        DEVICE = torch.device("cuda", rank)
    dist.init_process_group(
        BACKEND,
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=60),
    )
    # The rank leaves with os._exit, without destroy_process_group: under
    # heavy CPU load (load 25 on 12 cores, torch 2.6) Gloo's teardown hung
    # now and then after all collectives had finished, also after a barrier,
    # and _launch then reported a timeout. An error still ends the rank
    # with exit code 1 and its traceback on stderr.
    try:
        module = _module()
        if scenario == "update":
            _scenario_update(module, world, rank)
        elif scenario == "clip":
            _run(module, world, rank, clip=0.5)
            _run(module, world, rank, clip=1e6)  # no clipping happens
        elif scenario == "save":
            _scenario_save(module, world, rank, directory)
        elif scenario == "load":
            _scenario_load(module, world, rank, directory)
        else:
            raise ValueError(scenario)
        dist.barrier()  # no rank leaves while another still needs it
        code = 0
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def _scenario_update(module, world, rank):
    expected, actual, _, _, exact = _run(module, world, rank, clip=None)
    # The state is split: this rank holds about 1/world of the moments.
    total = sum(p.numel() for p in _flat(_parameters()))
    held = sum(
        bucket.moments["exp_avg"].numel()
        for bucket in actual._buckets
        if bucket.moments is not None
    )
    buckets = len(actual._buckets)
    if world > 1 and not held <= total / world + buckets:
        raise AssertionError(f"{held} of {total} moments on one rank")
    # Writing the state is a collective; only the target rank gets it.
    with pytest.raises(RuntimeError, match="consolidate_state_dict"):
        actual.state_dict()
    actual.consolidate_state_dict(to=world - 1)
    if rank == world - 1:
        _compare_state_dicts(
            actual.state_dict(), expected.state_dict(), exact, "gathered"
        )
    else:
        with pytest.raises(RuntimeError, match="consolidate_state_dict"):
            actual.state_dict()


def _scenario_save(module, world, rank, directory):
    expected, actual, expected_weights, actual_weights, exact = _run(
        module, world, rank, clip=None, steps=range(2)
    )
    actual.consolidate_state_dict()
    if rank == 0:
        torch.save(
            {
                "sharded": actual.state_dict(),
                "replicated": expected.state_dict(),
                "weights": [p.detach().clone() for p in _flat(actual_weights)],
                "exact": exact,
            },
            Path(directory) / "state.pt",
        )


def _scenario_load(module, world, rank, directory):
    saved = torch.load(
        Path(directory) / "state.pt", map_location="cpu", weights_only=False
    )
    step = 2

    def state(source):
        # torch.optim.Optimizer.load_state_dict keeps the given "step"
        # tensors and its step() then advances them in place: every load
        # gets its own copy (findings log).
        return copy.deepcopy(saved[source])

    def weights():
        parameters = _parameters()
        for parameter, value in zip(_flat(parameters), saved["weights"]):
            parameter.data.copy_(value.to(DEVICE))
        return parameters

    reference_weights = weights()
    reference = torch.optim.AdamW(_groups(reference_weights), **OPTIONS)
    reference.load_state_dict(state("replicated"))
    _set_summed(reference_weights, step, world, SCALE)
    reference.step()
    exact = saved["exact"] and world <= 2
    # The sharded checkpoint and the replicated one, into either optimizer.
    for source in ("sharded", "replicated"):
        other = weights()
        replicated = torch.optim.AdamW(_groups(other), **OPTIONS)
        replicated.load_state_dict(state(source))
        _set_summed(other, step, world, SCALE)
        replicated.step()
        _compare_weights(other, reference_weights, saved["exact"], source)

        parameters = weights()
        sharded = module.ShardedAdamW(
            _groups(parameters),
            **OPTIONS,
            gradient_scale=SCALE,
            bucket_bytes=BUCKET_BYTES,
        )
        sharded.load_state_dict(state(source))
        sharded.consolidate_state_dict()
        if rank == 0:
            _compare_state_dicts(
                sharded.state_dict(), saved[source], True, f"reload {source}"
            )
        _set_local(parameters, step, rank)
        sharded.step()
        _compare_weights(
            parameters, reference_weights, exact, f"{source} on {world} ranks"
        )
        sharded.consolidate_state_dict()
        if rank == 0:
            _compare_state_dicts(
                sharded.state_dict(),
                reference.state_dict(),
                exact,
                f"{source} on {world} ranks, after a step",
            )


def _launch(world, scenario, directory=""):
    if BACKEND not in ("gloo", "nccl"):
        raise ValueError("NJORD_TEST_BACKEND must be gloo or nccl")
    if BACKEND == "nccl" and torch.cuda.device_count() < world:
        pytest.skip(f"NCCL needs {world} visible CUDA devices")
    with tempfile.TemporaryDirectory(prefix="njord-zero1-") as store:
        processes = mp.spawn(
            _worker,
            args=(world, str(Path(store) / "store"), scenario, directory),
            nprocs=world,
            join=False,
        )
        deadline = time.monotonic() + LAUNCH_SECONDS
        while not processes.join(timeout=1):
            if time.monotonic() > deadline:
                for process in processes.processes:
                    process.terminate()
                raise AssertionError(f"{scenario} on {world} ranks timed out")


@pytest.mark.parametrize("world", [1, 2, 3, 4])
def test_updates_match_replicated_adamw(world):
    _launch(world, "update")


@pytest.mark.parametrize("world", [2, 3])
def test_clipping_matches_clip_grad_norm(world):
    _launch(world, "clip")


@pytest.mark.parametrize("saved,loaded", [(2, 1), (2, 3), (3, 2), (4, 4)])
def test_checkpoint_loads_with_another_number_of_ranks(saved, loaded):
    with tempfile.TemporaryDirectory(prefix="njord-zero1-ckpt-") as directory:
        _launch(saved, "save", directory)
        _launch(loaded, "load", directory)


def test_without_distributed_and_fresh_state():
    """One process without torch.distributed; a fresh state needs no
    collective (``ARModel.on_load_checkpoint`` takes one)."""
    module = _module()
    _, actual, _, _, _ = _run(module, 1, 0, clip=None)
    fresh = module.ShardedAdamW(_groups(_parameters()), **OPTIONS)
    reference = torch.optim.AdamW(_groups(_parameters()), **OPTIONS)
    if fresh.state_dict() != reference.state_dict():
        raise AssertionError("Fresh state differs from torch.optim.AdamW")
    actual.consolidate_state_dict()
    if not actual.state_dict()["state"]:
        raise AssertionError("No state after three steps")


def test_rejects_unsupported_options():
    module = _module()
    with pytest.raises(TypeError):
        module.ShardedAdamW(_flat(_parameters()), amsgrad=True)
    optimizer = module.ShardedAdamW(_flat(_parameters()))
    state = torch.optim.AdamW(_flat(_parameters()), amsgrad=True)
    for parameter in state.param_groups[0]["params"]:
        parameter.grad = torch.ones_like(parameter)
    state.step()
    with pytest.raises(ValueError, match="amsgrad"):
        optimizer.load_state_dict(state.state_dict())


# Lightning: the protocol of closure, hooks and checkpoints ------------------
# Module level: the spawned ranks unpickle the trainer and its callbacks.


class NoDDP(DDPStrategy):
    """As ``InstanceStrategy``: the ddp launch without DDP."""

    def configure_ddp(self):
        pass


class SumGradients(pl.Callback):
    """Today's reduction, for the replicated reference."""

    def on_after_backward(self, trainer, pl_module):
        for parameter in pl_module.parameters():
            if parameter.grad is not None:
                dist.all_reduce(parameter.grad)
                parameter.grad.mul_(SCALE)


class SaveAtEnd(pl.Callback):
    def __init__(self, path):
        self.path = str(path)

    def on_train_end(self, trainer, pl_module):
        trainer.save_checkpoint(self.path)  # on every rank


class Tiny(pl.LightningModule):
    def __init__(self, sharded):
        super().__init__()
        torch.manual_seed(3)
        self.first = torch.nn.Linear(5, 9, dtype=torch.float64)
        self.second = torch.nn.Linear(9, 1, dtype=torch.float64)
        self.sharded = sharded

    def training_step(self, batch, batch_idx):
        inputs, targets = batch
        output = self.second(torch.tanh(self.first(inputs)))
        return torch.nn.functional.mse_loss(output, targets)

    def configure_optimizers(self):
        if self.sharded:
            optimizer = _module().ShardedAdamW(
                self.parameters(),
                **OPTIONS,
                gradient_scale=SCALE,
                bucket_bytes=BUCKET_BYTES,
            )
        else:
            optimizer = torch.optim.AdamW(self.parameters(), **OPTIONS)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=4
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }


def _fit(sharded, directory, name, epochs, resume=None):
    generator = torch.Generator().manual_seed(11)
    data = torch.utils.data.TensorDataset(
        torch.randn(16, 5, generator=generator, dtype=torch.float64),
        torch.randn(16, 1, generator=generator, dtype=torch.float64),
    )
    path = Path(directory) / f"{name}.ckpt"
    trainer = pl.Trainer(
        max_epochs=epochs,
        accelerator="cpu",
        devices=2,
        strategy=NoDDP(start_method="spawn", process_group_backend="gloo"),
        callbacks=[SaveAtEnd(path)] + ([] if sharded else [SumGradients()]),
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        enable_checkpointing=False,
        deterministic=True,
    )
    trainer.fit(
        Tiny(sharded),
        torch.utils.data.DataLoader(data, batch_size=2, shuffle=False),
        ckpt_path=resume,
    )
    return torch.load(path, weights_only=False)


def test_lightning_fit_save_and_resume():
    """Two spawned CPU ranks: weights and checkpoints bit-identical to the
    replicated run, also after resuming from either checkpoint."""
    with tempfile.TemporaryDirectory(prefix="njord-zero1-pl-") as directory:
        sharded = _fit(True, directory, "sharded", 2)
        replicated = _fit(False, directory, "replicated", 2)
        _compare_checkpoints(sharded, replicated, "after 2 epochs")
        resumed = {}
        for name, source, flag in (
            ("sharded-from-sharded", "sharded", True),
            ("sharded-from-replicated", "replicated", True),
            ("replicated-from-sharded", "sharded", False),
            ("replicated-from-replicated", "replicated", False),
        ):
            resumed[name] = _fit(
                flag, directory, name, 3, resume=str(Path(directory) / f"{source}.ckpt")
            )
        for name, checkpoint in resumed.items():
            _compare_checkpoints(
                checkpoint, resumed["replicated-from-replicated"], name
            )


def _compare_checkpoints(actual, expected, label):
    for name, value in expected["state_dict"].items():
        _same(actual["state_dict"][name], value, True, f"{label}: {name}")
    _compare_state_dicts(
        actual["optimizer_states"][0],
        expected["optimizer_states"][0],
        True,
        f"{label}: optimizer",
    )
    if actual["lr_schedulers"] != expected["lr_schedulers"]:
        raise AssertionError(f"{label}: learning-rate schedule differs")
    steps = {
        float(value["step"])
        for value in actual["optimizer_states"][0]["state"].values()
    }
    if steps != {float(actual["global_step"])}:
        raise AssertionError(f"{label}: steps {steps}, {actual['global_step']}")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    pytest.main([__file__, "-q"])
