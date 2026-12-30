"""ZeRO-1 on the graph-parallel GraphEFM, against the serial model.

The GraphEFM fixture of test_graph_parallel.py takes two updates in float64,
once as the serial model with ``torch.optim.AdamW`` and once graph-parallel
with ``ShardedAdamW``, which sums the gradients itself. Weights and the
consolidated optimizer state must agree to float64 rounding. Buckets are small
(2 KiB) so that there are many of them, and slices cut tensors.

Default: CPU/Gloo on 1 to 4 ranks. NJORD_NWAY_BACKEND=nccl and
NJORD_NWAY_COUNTS select NCCL and the rank counts, as for the other gates.
"""

# Standard library
import copy
import importlib.util
import os
import tempfile
import time
from datetime import timedelta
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

BUCKET_BYTES = 2048
LR = 0.0007


def _sharded_adamw():
    spec = importlib.util.spec_from_file_location(
        "sharded_adamw", original.ROOT / "neural_lam/sharded_adamw.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ShardedAdamW


def _check(gp, device, policy, halo_cache=False):
    """policy: --ckpt_policy of the graph-parallel model"""
    torch.manual_seed(812)
    parallel, owners = original._graph_efm_fixture(device)
    parts = dist.get_world_size()
    if parts != 2:
        owners = {
            name: torch.arange(value.numel()) % parts
            for name, value in owners.items()
        }
    reference = copy.deepcopy(parallel)
    original.set_policy(parallel, policy)
    gp.install_graph_parallel(parallel, owners)
    parallel.halo_cache = halo_cache
    expected = torch.optim.AdamW(reference.parameters(), lr=LR)
    actual = _sharded_adamw()(
        parallel.parameters(), lr=LR, bucket_bytes=BUCKET_BYTES
    )
    if actual.defaults["weight_decay"] != expected.defaults["weight_decay"]:
        raise AssertionError("Other defaults than AdamW")
    if actual.has_state:
        raise AssertionError("State before the first update")
    for step in range(2):
        torch.manual_seed(901 + step)
        inputs = [
            original._leaf((2, 2, 6, features), device).detach()
            for features in (2, 2, 1)
        ]
        empty = torch.empty((2, 2, 0, 1), dtype=torch.float64, device=device)
        batch = (*inputs, empty, empty, None)
        expected.zero_grad(set_to_none=True)
        actual.zero_grad(set_to_none=True)
        torch.manual_seed(1101 + step)
        reference.training_step(batch).backward()
        expected.step()
        torch.manual_seed(1101 + step)
        parallel.training_step(gp.shard_batch(parallel, batch)).backward()
        actual.step()
        label = f"ZeRO-1 {policy} halo_cache={halo_cache} step {step}"
        original._compare_parameters(parallel, reference, label)
        if any(p.grad is not None for p in parallel.parameters()):
            raise AssertionError(f"{label}: a gradient survived the step")
    if not actual.has_state or (parts > 2 and len(actual._buckets) < 2):
        raise AssertionError("No state, or one bucket only")
    actual.consolidate_state_dict(to=0)
    if dist.get_rank() == 0:
        state = actual.state_dict()["state"]
        for index, values in expected.state_dict()["state"].items():
            for name, value in values.items():
                original._assert_close(
                    state[index][name], value.cpu(), f"{name} of {index}"
                )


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
        for policy in ("off", "internal", "unroll"):
            _check(gp, device, policy)
        for halo_cache in (False, True):
            _check(gp, device, "latent+internal", halo_cache)
    finally:
        dist.destroy_process_group()


COUNTS = [
    int(value)
    for value in os.environ.get("NJORD_NWAY_COUNTS", "1,2,3,4").split(",")
]


@pytest.mark.parametrize("parts", COUNTS)
def test_zero1_graph_efm(parts):
    backend = os.environ.get(
        "NJORD_NWAY_BACKEND", os.environ.get("NJORD_TEST_BACKEND", "gloo")
    )
    if backend not in ("gloo", "nccl"):
        raise ValueError("gloo or nccl required")
    if backend == "nccl" and torch.cuda.device_count() < parts:
        pytest.fail(f"NCCL gate requires {parts} visible CUDA devices")
    with tempfile.TemporaryDirectory(prefix="njord-zero1-efm-") as directory:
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
                raise AssertionError(f"{parts}-rank {backend} ZeRO-1 timed out")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "--noconftest", "-q"]))
