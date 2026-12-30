"""Graph-parallel GraphEFM under every checkpoint policy, with the halo cache.

The comparison with the serial model is ``_check_graph_efm`` of
test_graph_parallel.py: loss, module outputs, gradients, AdamW updates, and
the number of halo exchanges the recomputation repeats.

Default: CPU/Gloo. Set NJORD_NWAY_BACKEND=nccl and NJORD_NWAY_COUNTS=1,2,3,4
on an allocation with enough visible GPUs for the CUDA/NCCL version.
"""

# Standard library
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


def _check_guards(gp, device):
    """A second installation and the removed modes are rejected."""
    model, owners = original._graph_efm_fixture(device)
    parts = dist.get_world_size()
    owners = {
        name: torch.arange(value.numel()) % parts
        for name, value in owners.items()
    }
    for mode in ("assembled", "owner_valid"):
        try:
            gp.install_graph_parallel(model, owners, mode=mode)
        except ValueError as error:
            if "was removed" not in str(error):
                raise
        else:
            raise AssertionError(f"Mode {mode} must be rejected")
    gp.install_graph_parallel(model, owners, mode="sharded")
    try:
        gp.install_graph_parallel(model, owners)
    except ValueError:
        pass
    else:
        raise AssertionError("Second installation must be rejected")


def _worker(rank, parts, rendezvous, backend):
    torch.set_num_threads(1)
    device = torch.device("cpu")
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    elif backend == "filetest":
        helper = original._source_module(
            "sharded_file_transport",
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
        _check_guards(gp, device)
        step_level = ("unroll", "unroll+internal", "latent", "latent+internal")
        for policy in ("internal", *step_level):
            original._check_graph_efm(gp, device, policy)
        for policy in step_level:
            original._check_graph_efm(gp, device, policy, halo_cache=True)
    finally:
        dist.destroy_process_group()


COUNTS = [
    int(value)
    for value in os.environ.get("NJORD_NWAY_COUNTS", "1,2,3,4").split(",")
]


@pytest.mark.parametrize("parts", COUNTS)
def test_graph_efm_with_every_checkpoint_policy(parts):
    backend = os.environ.get(
        "NJORD_NWAY_BACKEND", os.environ.get("NJORD_TEST_BACKEND", "gloo")
    )
    if parts < 1 or backend not in ("gloo", "nccl", "filetest"):
        raise ValueError("Positive rank count and gloo/nccl/filetest required")
    if backend == "nccl" and (
        not dist.is_nccl_available() or torch.cuda.device_count() < parts
    ):
        pytest.fail(f"NCCL gate requires {parts} visible CUDA devices")
    with tempfile.TemporaryDirectory(prefix="njord-sharded-") as directory:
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
                raise AssertionError(f"{parts}-rank {backend} gate timed out")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "--noconftest", "-q"]))
