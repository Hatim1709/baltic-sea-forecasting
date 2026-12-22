"""ShardedAdamW with ``reduce_in_backward=True`` (ZeRO-2).

The gradients now come from a real backward pass, so the per-parameter hooks
fire and buckets are reduce-scattered during backward. References:

* ZeRO-1 (``ShardedAdamW`` without ``reduce_in_backward``) given the same
  per-rank gradients. Where every parameter is accumulated once per pass,
  each bucket is reduce-scattered once from the same flat tensor in both, so
  the weights must be **bit-identical** on 1 to 4 ranks.
* The replicated ``torch.optim.AdamW`` with the summed gradient, where two
  backward passes run before each step (gradient accumulation: ZeRO-2 then
  reduces each pass separately, which changes the order of additions):
  float64 rounding.

Autograd sums all uses of a parameter within one backward pass before it
accumulates the gradient, so each hook fires once per pass (non-reentrant
checkpointing included).

Also checked: buckets are reduced during backward and not after it, a
parameter unused in the last update no longer holds its bucket back, ranks
with different counts raise on every rank, ``zero_grad`` discards reduced
slices, and a Lightning fit gives what the replicated run gives.

CPU/Gloo by default; ``NJORD_TEST_BACKEND=nccl`` runs the distributed cases
with NCCL, one GPU per rank.
"""

# Standard library
import faulthandler
import importlib.util
import os
import sys
import tempfile
import time
import traceback
from datetime import timedelta
from pathlib import Path

# Third-party
import pytest
import pytorch_lightning as pl
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from pytorch_lightning.strategies import DDPStrategy

ROOT = Path(__file__).resolve().parents[1]
SHAPES = [[(7, 5), (7,), (3, 7), (4,)], [(11,), (2, 3)]]
OPTIONS = dict(lr=0.01, betas=(0.9, 0.95), weight_decay=0.1)
GROUP_OPTIONS = [{}, dict(lr=0.003, weight_decay=0.0, betas=(0.8, 0.9))]
BUCKET_BYTES = 20 * 8  # 20 float64 elements: tensors cut, buckets padded
SCALE = 0.5
STEPS = 3
RTOL, ATOL = 1e-12, 1e-15
BACKEND = os.environ.get("NJORD_TEST_BACKEND", "gloo")
LAUNCH_SECONDS = 180
DEVICE = torch.device("cpu")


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


def _flat(parameters):
    return [parameter for params in parameters for parameter in params]


def _used(step, group, index):
    """Whether the objective uses a parameter; the same on every rank."""
    if (group, index) == (0, 3):
        return step == 1
    if (group, index) == (1, 1):
        return step != 1
    return True


def _part(step, rank, group, index, use):
    generator = torch.Generator().manual_seed(
        100000 * use + 10000 * step + 100 * rank + 10 * group + index
    )
    return torch.randn(
        SHAPES[group][index], generator=generator, dtype=torch.float64
    ).to(DEVICE)


def _objective(parameters, step, rank, pass_=0, probe=None):
    """sum_p <p, G_p>: d/dp is exactly the rank's G_p (summed over uses).

    Backward runs the terms in reverse order of creation, so it accumulates
    group 1 first. ``probe()`` is called from a hook on a tensor created
    between the two groups: after group 1, before group 0.
    """
    total = torch.zeros((), dtype=torch.float64, device=DEVICE)
    for group in range(len(parameters)):
        if group == 1 and probe is not None:
            total = total.clone()
            total.register_hook(lambda gradient: probe() or gradient)
        for index in range(len(parameters[group])):
            parameter = parameters[group][index]
            if _used(step, group, index):
                part = _part(step, rank, group, index, pass_)
                total = total + (parameter * part).sum()
    return total


def _local_gradient(step, rank, group, index, passes=1):
    if not _used(step, group, index):
        return None
    total = _part(step, rank, group, index, 0)
    for pass_ in range(1, passes):
        total = total + _part(step, rank, group, index, pass_)
    return total


def _summed_gradient(step, world, group, index, passes=1):
    parts = [_local_gradient(step, r, group, index, passes) for r in range(world)]
    if parts[0] is None:
        return None
    total = torch.zeros(SHAPES[group][index], dtype=torch.float64, device=DEVICE)
    for part in parts:
        total = total + part
    return total * SCALE


def _same(actual, expected, exact, label):
    if exact:
        if not torch.equal(actual, expected):
            difference = (actual - expected).abs().max().item()
            raise AssertionError(f"{label}: not bit-identical ({difference})")
    else:
        torch.testing.assert_close(actual, expected, rtol=RTOL, atol=ATOL, msg=label)


def _compare(actual, expected, exact, label):
    for a, b in zip(_flat(actual), _flat(expected)):
        _same(a.detach(), b.detach(), exact, label)


def _sharded(module, parameters, stage2, bucket_bytes=BUCKET_BYTES):
    return module.ShardedAdamW(
        _groups(parameters),
        **OPTIONS,
        gradient_scale=SCALE,
        bucket_bytes=bucket_bytes,
        reduce_in_backward=stage2,
    )


def _count_reductions(optimizer):
    """Wrap the reduce-scatter to count it."""
    calls = []
    original = optimizer._reduce_scatter

    def counted(output, flat):
        calls.append(flat.numel())
        return original(output, flat)

    optimizer._reduce_scatter = counted
    return calls


def _scenario_once(module, world, rank):
    """Each parameter accumulated once: ZeRO-2 bit-identical to ZeRO-1."""
    stage1_weights, stage2_weights = _parameters(), _parameters()
    stage1 = _sharded(module, stage1_weights, False)
    stage2 = _sharded(module, stage2_weights, True)
    reductions = _count_reductions(stage2)
    for step in range(STEPS):
        for group, params in enumerate(stage1_weights):
            for index, parameter in enumerate(params):
                parameter.grad = _local_gradient(step, rank, group, index)
        stage1.step()

        stage2.zero_grad()
        seen = {}

        def probe():
            # Backward has reached group 0: the buckets holding only group 1
            # parameters must already be reduced.
            seen["reduced"] = len(stage2._accumulators)
            seen["holding"] = sum(
                p.grad is not None for p in stage2_weights[1]
            )

        _objective(stage2_weights, step, rank, probe=probe).backward()
        # In step 1 parameter 1.1 is unused, so the group-1 bucket waits for
        # it and is reduced in step (still exact, checked below).
        if step != 1:
            if not seen.get("reduced"):
                raise AssertionError(f"step {step}: nothing reduced in backward")
            if seen["holding"]:
                raise AssertionError(
                    f"step {step}: {seen['holding']} group-1 gradients whole"
                )
        whole = [
            (g, i)
            for g, params in enumerate(stage2_weights)
            for i, p in enumerate(params)
            if p.grad is not None
        ]
        # Buckets of 20 elements: [0.0] [0.1] [0.2] [0.3] [1.0 1.1]. Only the
        # incomplete bucket of step 1 still holds a whole gradient.
        expected_whole = [(1, 0)] if step == 1 else []
        if whole != expected_whole:
            raise AssertionError(f"step {step}: whole gradients left {whole}")
        stage2.step()
        _compare(stage2_weights, stage1_weights, True, f"step {step}")
        if stage2._accumulators or any(
            p.grad is not None for p in _flat(stage2_weights)
        ):
            raise AssertionError("Gradients or slices survived the step")
    if len(reductions) < STEPS:
        raise AssertionError(f"Only {len(reductions)} reductions")


def _scenario_accumulate(module, world, rank):
    """Two backward passes per step: against replicated AdamW; each pass
    reduces each complete bucket once."""
    expected_weights, actual_weights = _parameters(), _parameters()
    expected = torch.optim.AdamW(_groups(expected_weights), **OPTIONS)
    actual = _sharded(module, actual_weights, True)
    reductions = _count_reductions(actual)
    per_pass = []
    for step in range(STEPS):
        for group, params in enumerate(expected_weights):
            for index, parameter in enumerate(params):
                parameter.grad = _summed_gradient(step, world, group, index, 2)
        expected.step()
        actual.zero_grad()
        for pass_ in range(2):
            before = len(reductions)
            _objective(actual_weights, step, rank, pass_).backward()
            per_pass.append(len(reductions) - before)
        actual.step()
        _compare(actual_weights, expected_weights, False, f"step {step}")
    # Step 0: buckets [0.0] [0.1] [0.2] [1.0 1.1] complete in each pass.
    if per_pass[:2] != [4, 4]:
        raise AssertionError(f"Reductions per pass {per_pass}")


def _scenario_mismatch(module, world, rank):
    """Rank 0 uses parameter 0.0, the others do not. One bucket per group
    and 0.1 is never used, so no bucket completes in backward, the
    collectives still pair, and step must raise on every rank."""
    parameters = _parameters()
    optimizer = _sharded(module, parameters, True, bucket_bytes=2**20)
    first, second = parameters[0][0], parameters[0][2]
    loss = (second * 3).sum()
    if rank == 0:
        loss = loss + (first * 5).sum()
    loss.backward()
    with pytest.raises(RuntimeError, match="different number of times"):
        optimizer.step()


def _scenario_zero_grad(module, world, rank):
    """zero_grad between backward and step discards the reduced slices."""
    reference_weights, actual_weights = _parameters(), _parameters()
    reference = _sharded(module, reference_weights, True)
    actual = _sharded(module, actual_weights, True)
    _objective(actual_weights, 0, rank).backward()
    if not actual._accumulators:
        raise AssertionError("Nothing reduced in backward")
    actual.zero_grad()
    for optimizer, weights in ((reference, reference_weights), (actual, actual_weights)):
        _objective(weights, 1, rank).backward()
        optimizer.step()
    _compare(actual_weights, reference_weights, True, "after zero_grad")


def _worker(rank, world, rendezvous, scenario):
    global DEVICE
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
    try:
        module = _module()
        {
            "once": _scenario_once,
            "accumulate": _scenario_accumulate,
            "mismatch": _scenario_mismatch,
            "zero_grad": _scenario_zero_grad,
        }[scenario](module, world, rank)
        dist.barrier()
        code = 0
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)  # see test_sharded_adamw.py: Gloo teardown hangs


def _launch(world, scenario):
    if BACKEND not in ("gloo", "nccl"):
        raise ValueError("NJORD_TEST_BACKEND must be gloo or nccl")
    if BACKEND == "nccl" and torch.cuda.device_count() < world:
        pytest.skip(f"NCCL needs {world} visible CUDA devices")
    with tempfile.TemporaryDirectory(prefix="njord-zero2-") as store:
        processes = mp.spawn(
            _worker,
            args=(world, str(Path(store) / "store"), scenario),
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
def test_once_bit_identical_to_zero1(world):
    _launch(world, "once")


@pytest.mark.parametrize("world", [2, 3])
def test_accumulation_matches_replicated(world):
    _launch(world, "accumulate")


def test_different_counts_raise_on_every_rank():
    _launch(2, "mismatch")


def test_zero_grad_discards_reduced_slices():
    _launch(2, "zero_grad")


def test_without_distributed():
    """One process, no process group: hooks and step still work."""
    module = _module()
    expected_weights, actual_weights = _parameters(), _parameters()
    expected = torch.optim.AdamW(_groups(expected_weights), **OPTIONS)
    actual = _sharded(module, actual_weights, True)
    for step in range(STEPS):
        for group, params in enumerate(expected_weights):
            for index, parameter in enumerate(params):
                parameter.grad = _summed_gradient(step, 1, group, index)
        expected.step()
        actual.zero_grad()
        _objective(actual_weights, step, 0).backward()
        actual.step()
        _compare(actual_weights, expected_weights, False, f"step {step}")
    # 1.1 was unused in step 1 and used again in step 2.
    if actual._expected[4:] != [1, 1]:
        raise AssertionError(f"Learned counts {actual._expected}")


# Lightning ------------------------------------------------------------------


class NoDDP(DDPStrategy):
    def configure_ddp(self):
        pass


class SumGradients(pl.Callback):
    def on_after_backward(self, trainer, pl_module):
        for parameter in pl_module.parameters():
            if parameter.grad is not None:
                dist.all_reduce(parameter.grad)
                parameter.grad.mul_(SCALE)


class Record(pl.Callback):
    def __init__(self, path):
        self.path = str(path)

    def on_train_end(self, trainer, pl_module):
        if trainer.global_rank == 0:
            torch.save(
                {k: v.detach().cpu() for k, v in pl_module.state_dict().items()},
                self.path,
            )


class Tiny(pl.LightningModule):
    def __init__(self, stage):
        super().__init__()
        torch.manual_seed(3)
        self.first = torch.nn.Linear(5, 9, dtype=torch.float64)
        self.second = torch.nn.Linear(9, 1, dtype=torch.float64)
        self.stage = stage

    def training_step(self, batch, batch_idx):
        inputs, targets = batch
        output = self.second(torch.tanh(self.first(inputs)))
        return torch.nn.functional.mse_loss(output, targets)

    def configure_optimizers(self):
        if self.stage:
            return _module().ShardedAdamW(
                self.parameters(),
                **OPTIONS,
                gradient_scale=SCALE,
                bucket_bytes=BUCKET_BYTES,
                reduce_in_backward=self.stage == 2,
            )
        return torch.optim.AdamW(self.parameters(), **OPTIONS)


def _fit(stage, directory):
    generator = torch.Generator().manual_seed(11)
    data = torch.utils.data.TensorDataset(
        torch.randn(16, 5, generator=generator, dtype=torch.float64),
        torch.randn(16, 1, generator=generator, dtype=torch.float64),
    )
    path = Path(directory) / f"stage{stage}.pt"
    trainer = pl.Trainer(
        max_epochs=2,
        accelerator="cpu",
        devices=2,
        strategy=NoDDP(start_method="spawn", process_group_backend="gloo"),
        callbacks=[Record(path)] + ([] if stage else [SumGradients()]),
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        enable_checkpointing=False,
        deterministic=True,
    )
    trainer.fit(
        Tiny(stage), torch.utils.data.DataLoader(data, batch_size=2, shuffle=False)
    )
    return torch.load(path)


def test_lightning_fit_matches_replicated():
    """Two spawned CPU ranks, 16 updates: ZeRO-2 weights bit-identical to
    the replicated run (two ranks: the sum does not depend on the order)."""
    with tempfile.TemporaryDirectory(prefix="njord-zero2-pl-") as directory:
        replicated = _fit(0, directory)
        stage2 = _fit(2, directory)
    for name, value in replicated.items():
        _same(stage2[name], value, True, name)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    pytest.main([__file__, "-q"])
