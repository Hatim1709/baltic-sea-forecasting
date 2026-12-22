"""ZeRO-2 on the graph-parallel GraphEFM, against ZeRO-1 and the serial model.

Three copies of the GraphEFM fixture of ``test_graph_parallel_owner_valid``
take two updates in float64:

* the serial model with ``torch.optim.AdamW``;
* the graph-parallel model with ``ShardedAdamW`` (ZeRO-1);
* the graph-parallel model with ``ShardedAdamW(reduce_in_backward=True)``
  (ZeRO-2), the same bucket layout.

Each parameter is accumulated once per backward pass, so ZeRO-2 reduce-
scatters exactly the flat buckets ZeRO-1 does, only earlier: its weights must
be **bit-identical** to ZeRO-1 on the CPU (to float64 rounding on CUDA, whose
scatter-adds use atomics), and both equal to the serial model to float64
rounding. Buckets are small (2 KiB) so that many complete during backward;
the test checks that reduce-scatters ran inside backward (with the halo
exchanges in between) and that few whole gradients survive it. Owner-valid
and sharded mode, with and without the real non-reentrant checkpoint.

Default: CPU/Gloo on 1 to 4 ranks. NJORD_NWAY_BACKEND=nccl and
NJORD_NWAY_COUNTS select NCCL and the rank counts, as for the owner-valid
gates.
"""

import copy
import importlib.util
import os
import tempfile
import time
from datetime import timedelta
from pathlib import Path
from types import MethodType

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

BUCKET_BYTES = 2048
LR = 0.0007


def _sharded_adamw():
    spec = importlib.util.spec_from_file_location(
        "sharded_adamw", original.ROOT / "neural_lam/sharded_adamw.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ShardedAdamW


def _check(gp, device, checkpoint, mode, granularity=None, halo_cache=False):
    """granularity, halo_cache: only on runtimes with per-layer
    checkpointing and the halo cache (the serial reference checkpoints whole
    steps either way)."""
    ShardedAdamW = _sharded_adamw()
    torch.manual_seed(812)
    model, owners = original._graph_efm_fixture(device)
    parts = dist.get_world_size()
    if parts != 2:
        owners = {
            name: torch.arange(value.numel()) % parts
            for name, value in owners.items()
        }
    if checkpoint:
        model.grad_checkpointing = True
        model.unroll_ckpt_func = MethodType(
            owner_valid._real_checkpoint_method(), model
        )
    reference = copy.deepcopy(model)
    if granularity is not None:
        reference.checkpoint_granularity = "step"
        model.checkpoint_granularity = granularity
    stage1_model = copy.deepcopy(model)
    stage2_model = model
    for parallel in (stage1_model, stage2_model):
        gp.install_graph_parallel(parallel, owners, mode=mode)
        parallel.halo_cache = halo_cache
    expected = torch.optim.AdamW(reference.parameters(), lr=LR)
    stage1 = ShardedAdamW(
        stage1_model.parameters(), lr=LR, bucket_bytes=BUCKET_BYTES
    )
    stage2 = ShardedAdamW(
        stage2_model.parameters(),
        lr=LR,
        bucket_bytes=BUCKET_BYTES,
        reduce_in_backward=True,
    )
    for name, value in (("stage1", stage1), ("stage2", stage2)):
        if value.defaults["weight_decay"] != expected.defaults["weight_decay"]:
            raise AssertionError(f"{name}: other defaults than AdamW")
    parameters = list(stage2_model.parameters())
    reductions = []
    original_reduce_scatter = stage2._reduce_scatter

    def counted(output, flat):
        reductions.append(flat.numel())
        return original_reduce_scatter(output, flat)

    stage2._reduce_scatter = counted

    for step in range(2):
        torch.manual_seed(901 + step)
        inputs = [
            original._leaf((2, 2, 6, 2), device),
            original._leaf((2, 2, 6, 2), device),
            original._leaf((2, 2, 6, 1), device),
        ]
        empty = torch.empty((2, 2, 0, 1), dtype=torch.float64, device=device)
        for optimizer in (expected, stage1, stage2):
            optimizer.zero_grad(set_to_none=True)

        torch.manual_seed(1101 + step)
        reference.training_step(
            ([value.detach().clone() for value in inputs] + [empty, empty, None])
        ).backward()
        expected.step()

        for parallel, optimizer in ((stage1_model, stage1), (stage2_model, stage2)):
            torch.manual_seed(1101 + step)
            batch = (*[value.detach().clone() for value in inputs], empty, empty, None)
            if mode == "sharded":
                batch = gp.shard_batch(parallel, batch)
            loss = parallel.training_step(batch)
            if optimizer is stage2:
                before = len(reductions)
                loss.backward()
                during = len(reductions) - before
                whole = sum(p.grad is not None for p in parameters)
                if during < 2:
                    raise AssertionError(
                        f"{mode} step {step}: {during} reduce-scatters in "
                        f"backward, {len(stage2._buckets)} buckets"
                    )
                if whole > len(parameters) // 2:
                    raise AssertionError(
                        f"{mode} step {step}: {whole} of {len(parameters)} "
                        "gradients still whole after backward"
                    )
            else:
                loss.backward()
            optimizer.step()

        label = (
            f"{mode} checkpoint={checkpoint} granularity={granularity} "
            f"halo_cache={halo_cache} step {step}"
        )
        for actual, other in zip(stage2_model.parameters(), stage1_model.parameters()):
            if device.type == "cpu":
                if not torch.equal(actual, other):
                    difference = (actual - other).abs().max().item()
                    raise AssertionError(f"{label}: ZeRO-2 != ZeRO-1 ({difference})")
            else:
                # CUDA scatter-adds use atomics: two copies of the model need
                # not agree to the last bit, whatever the optimizer does.
                torch.testing.assert_close(
                    actual, other, rtol=1e-12, atol=1e-14,
                    msg=f"{label}: ZeRO-2 != ZeRO-1",
                )
        original._compare_parameters(stage2_model, reference, f"ZeRO-2 {label}")
        if any(p.grad is not None for p in parameters):
            raise AssertionError(f"{label}: a gradient survived the step")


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
        timeout=timedelta(seconds=120),
    )
    try:
        gp = original._load_real_modules()
        for mode in ("owner_valid", "sharded"):
            for checkpoint in (False, True):
                _check(gp, device, checkpoint, mode)
            if hasattr(gp, "record_and_replay_halos"):
                # Nested checkpointing with and without the halo cache.
                for halo_cache in (False, True):
                    _check(gp, device, True, mode, "both", halo_cache)
    finally:
        dist.destroy_process_group()


COUNTS = [
    int(value)
    for value in os.environ.get("NJORD_NWAY_COUNTS", "1,2,3,4").split(",")
]


@pytest.mark.parametrize("parts", COUNTS)
def test_zero2_graph_efm(parts):
    backend = os.environ.get(
        "NJORD_NWAY_BACKEND", os.environ.get("NJORD_TEST_BACKEND", "gloo")
    )
    if backend not in ("gloo", "nccl"):
        raise ValueError("gloo or nccl required")
    if backend == "nccl" and torch.cuda.device_count() < parts:
        pytest.fail(f"NCCL gate requires {parts} visible CUDA devices")
    with tempfile.TemporaryDirectory(prefix="njord-zero2-efm-") as directory:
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
                raise AssertionError(f"{parts}-rank {backend} ZeRO-2 timed out")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "--noconftest", "-q"]))
