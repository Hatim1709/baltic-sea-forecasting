"""Variable-rank correctness gates for the actual Njord layer/model code.

Default: real CPU/Gloo. Explicit NJORD_TEST_BACKEND=filetest substitutes only
transport in socket-restricted environments; it is not Gloo/NCCL evidence.
Set NJORD_NWAY_BACKEND=nccl and NJORD_NWAY_COUNTS=1,2,3,4 on an allocation
with four visible GPUs to run the same gates with CUDA/NCCL.
"""

import os
import tempfile
import time
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

if __package__:
    from . import test_graph_parallel as original
else:
    import test_graph_parallel as original


def _cases(parts):
    send = [rank % parts for rank in (0, 0, 1, 2, 3, 0, 1)]
    receive = [rank % parts for rank in (0, 1, 2, 3, 0, 1)]
    pairs = [
        (0, 1),
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 0),
        (2, 3),
        (3, 1),
        (4, 2),
        (5, 4),
        (6, 0),
        (2, 4),
    ]
    for aggregation in ("sum", "mean"):
        for kind in ("interaction", "propagation", "flexible"):
            yield {
                "name": f"{parts}-way-{kind}-{aggregation}",
                "kind": kind,
                "pairs": pairs,
                "send_owner": send,
                "recv_owner": receive,
                "dims": (3, 4, 2) if kind == "flexible" else (4, 4, 4),
                "aggregation": aggregation,
                "propagation": False,
                "update_edges": True,
            }
        yield {
            "name": f"{parts}-way-flexible-propagation-{aggregation}",
            "kind": "flexible",
            "pairs": pairs,
            "send_owner": send,
            "recv_owner": receive,
            "dims": (3, 4, 2),
            "aggregation": aggregation,
            "propagation": True,
        }
    for name, edges in (("empty", []), ("one-way", [(0, 1), (0, 1), (0, 2)])):
        yield {
            "name": f"{parts}-way-{name}",
            "kind": "interaction",
            "pairs": edges,
            "send_owner": [0, 0, 0],
            "recv_owner": [0, min(1, parts - 1), min(2, parts - 1), 0],
            "aggregation": "mean",
            "update_edges": True,
        }


def _worker(rank, parts, rendezvous, backend):
    torch.set_num_threads(1)
    device = torch.device("cpu")
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    elif backend == "filetest":
        helper = original._source_module(
            "nway_file_transport",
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
        for case in _cases(parts):
            original._check_one_layer(gp, case, device)
        # The original hierarchical GraphEFM equations, learned prior,
        # encoder, decoder, two forecast steps, and two AdamW updates.
        original._check_graph_efm(gp, device, optimizer_class=torch.optim.AdamW)
    finally:
        dist.destroy_process_group()


COUNTS = [
    int(value)
    for value in os.environ.get("NJORD_NWAY_COUNTS", "1,2,3,4").split(",")
]


@pytest.mark.parametrize("parts", COUNTS)
def test_variable_rank_layers_and_graph_efm(parts):
    backend = os.environ.get(
        "NJORD_NWAY_BACKEND", os.environ.get("NJORD_TEST_BACKEND", "gloo")
    )
    if parts < 1 or backend not in ("gloo", "nccl", "filetest"):
        raise ValueError("Positive rank count and gloo/nccl/filetest required")
    if backend == "nccl" and (
        not dist.is_nccl_available() or torch.cuda.device_count() < parts
    ):
        pytest.fail(f"NCCL gate requires {parts} visible CUDA devices")
    with tempfile.TemporaryDirectory(prefix="njord-nway-") as directory:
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


def test_peer_schedules_preserve_sorted_halos_and_duplicate_consumers():
    gp = original._load_real_modules()
    edges = original._edge_tensor(
        [(0, 1), (0, 1), (0, 2), (0, 3), (2, 0), (3, 0)], "cpu"
    )
    owners = torch.arange(4)
    plans = [
        gp.build_receiver_partition(edges, owners, owners, rank, 4)
        for rank in range(4)
    ]
    assert plans[0].send_ids.tolist() == [0]
    assert plans[0].halo_node_ids.tolist() == [2, 3]
    for peer in (1, 2, 3):
        assert plans[0].send_ids_by_peer[peer].tolist() == [0]
        assert plans[peer].recv_ids_by_peer[0].tolist() == [0]
    for rank, plan in enumerate(plans):
        for peer, ids in plan.send_ids_by_peer.items():
            assert torch.equal(ids, plans[peer].recv_ids_by_peer[rank])
        for peer, ids in plan.recv_ids_by_peer.items():
            assert torch.equal(
                plan.sender_global_ids[plan.recv_local_indices_by_peer[peer]],
                ids,
            )


def test_launch_geometry_from_actual_runner_source():
    # Exercise the exact no-I/O launcher guard without importing datastores.
    namespace = {"os": os}
    original._selected_definitions(
        original.ROOT / "neural_lam/train_graph_parallel.py",
        {"_launch_geometry"},
        namespace,
    )
    geometry = namespace["_launch_geometry"]
    for parts in (1, 2, 3, 4):
        assert geometry(
            {
                "WORLD_SIZE": str(parts),
                "RANK": str(parts - 1),
                "LOCAL_RANK": "0",
            }
        ) == (parts, parts - 1, 0)
    for bad in (
        {},
        {"WORLD_SIZE": "0", "RANK": "0", "LOCAL_RANK": "0"},
        {"WORLD_SIZE": "3", "RANK": "3", "LOCAL_RANK": "0"},
    ):
        with pytest.raises(RuntimeError):
            geometry(bad)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "--noconftest", "-q"]))
