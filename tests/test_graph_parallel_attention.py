"""Correctness gates for sparse attention layers in graph-parallel mode.

``BipartiteEdgeAttention`` (the layers of ``--attention_sites``) is executed
by the same receiver-owned adapter as the original layers. These gates
compare it with the unmodified serial layer and the serial GraphEFM
objective in float64, on 1 to 4 ranks and in all three modes (assembled,
owner-valid, sharded):

* single layers: both residual forms, both edge modes, with and without
  returned edges, with and without a fixed receiver count, duplicate edges,
  a receiver without incoming edges, an empty edge set and a rank that only
  sends. Outputs, the (summed) probe loss, input gradients, parameter
  gradients and parameters after three SGD updates;
* GraphEFM with attention at the same-level sites, at all sites, and at all
  sites with the edge features as a score bias: module outputs, the
  objective, gradients, parameters and optimizer state after two AdamW
  updates, without checkpointing and with the checkpoint policies, with and
  without the halo cache;
* a layer class without an adapter is refused before the model is changed.

The checks themselves are those of tests/test_graph_parallel.py and
tests/test_graph_parallel_owner_valid.py; only the layers differ.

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
    from . import test_graph_parallel_nway as nway
    from . import test_graph_parallel_owner_valid as owner_valid
else:
    # Third-party
    import test_graph_parallel as original
    import test_graph_parallel_nway as nway
    import test_graph_parallel_owner_valid as owner_valid

SAME_LEVEL = ("decoder.intra", "encoder.intra", "prior.intra")
# The fixture's default mesh width 5 has no divisor for two heads; 6 does,
# and so does the grid width 4 of the grid-to-mesh and mesh-to-grid sites.
FIXTURES = {
    "same-level": {
        "hidden_dim": 6,
        "attention_sites": SAME_LEVEL,
        "attention_heads": 2,
    },
    "all": {"hidden_dim": 6, "attention_sites": ("all",), "attention_heads": 2},
    "all-bias": {
        "hidden_dim": 6,
        "attention_sites": ("all",),
        "attention_heads": 2,
        "attention_edge_mode": "bias",
    },
}
# Policies checked per fixture in the owner-valid and sharded modes
POLICIES = {
    "same-level": (
        "unroll",
        "internal",
        "unroll+internal",
        "selective",
        "latent",
        "latent+internal",
    ),
    "all": ("unroll", "internal", "unroll+internal", "latent+internal"),
    "all-bias": ("internal",),
}
HALO_CACHE_POLICIES = {
    "same-level": ("unroll", "latent+internal"),
    "all": ("unroll+internal",),
    "all-bias": (),
}


def _cases(parts):
    """Attention layers on the edge sets of the n-way gate.

    7 senders, 6 receivers; edge (0, 1) twice; receiver 5 has no incoming
    edge; sender 0 is read by receivers of several ranks.
    """
    template = next(nway._cases(parts))
    for residual in ("receiver", "aggregate"):
        for edge_mode in ("key_value", "bias"):
            for return_edges in (False, True):
                yield {
                    "name": (
                        f"{parts}-way-attention-{residual}-{edge_mode}"
                        f"-edges{return_edges}"
                    ),
                    "kind": "attention",
                    "pairs": template["pairs"],
                    "send_owner": template["send_owner"],
                    "recv_owner": template["recv_owner"],
                    # Output width 6 (receiver) or 4 (aggregate), two heads
                    "dims": (4, 6, 2),
                    "heads": 2,
                    "residual": residual,
                    "edge_mode": edge_mode,
                    "return_edges": return_edges,
                    # Left open in half of the cases, as at the same-level,
                    # up and down sites
                    "fixed_num_rec": residual == "aggregate",
                }
    for name, edges in (("empty", []), ("one-way", [(0, 1), (0, 1), (0, 2)])):
        for fixed in (True, False):
            yield {
                "name": f"{parts}-way-attention-{name}-fixed{fixed}",
                "kind": "attention",
                "pairs": edges,
                "send_owner": [0, 0, 0],
                "recv_owner": [0, min(1, parts - 1), min(2, parts - 1), 0],
                "dims": (4, 4, 4),
                "heads": 2,
                "residual": "receiver",
                "edge_mode": "key_value",
                "return_edges": True,
                "fixed_num_rec": fixed,
            }


def _attention_layers(model):
    # First-party
    from neural_lam.bipartite_attention import BipartiteEdgeAttention

    return [
        module
        for module in model.modules()
        if isinstance(module, BipartiteEdgeAttention)
    ]


def _check_fixtures_hold_attention(device):
    """The fixtures really build attention layers, and where expected."""
    # First-party
    from neural_lam.interaction_net import FlexibleNet, InteractionNet

    expected_original = {"same-level": True, "all": False, "all-bias": False}
    for name, options in FIXTURES.items():
        model, _ = original._graph_efm_fixture(device, **options)
        attention = _attention_layers(model)
        originals = [
            module
            for module in model.modules()
            if isinstance(module, (InteractionNet, FlexibleNet))
        ]
        if not attention or bool(originals) != expected_original[name]:
            raise AssertionError(
                f"Fixture {name}: {len(attention)} attention and "
                f"{len(originals)} original layers"
            )
        modes = {layer.edge_mode for layer in attention}
        if modes != {options.get("attention_edge_mode", "key_value")}:
            raise AssertionError(f"Fixture {name}: edge modes {modes}")


def _check_all_layers_adapted(gp, device, mode):
    """After the install no attention layer is left outside an adapter."""
    for name, options in FIXTURES.items():
        model, owners = original._graph_efm_fixture(device, **options)
        parts = dist.get_world_size()
        owners = {
            key: torch.arange(value.numel()) % parts
            for key, value in owners.items()
        }
        counts = gp.install_graph_parallel(model, owners, mode=mode)
        adapted = {
            id(module.local_layer)
            for module in model.modules()
            if isinstance(module, gp.ReceiverOwnedLayer)
        }
        attention = _attention_layers(model)
        if any(id(layer) not in adapted for layer in attention):
            raise AssertionError(f"Fixture {name}: unadapted attention layer")
        if any(count == 0 for count in counts.values()):
            raise AssertionError(f"Fixture {name}: unadapted relation {counts}")
        if name == "all" and len(adapted) != len(attention):
            raise AssertionError("Fixture all: an original layer was adapted")


def _check_unsupported_layer_is_refused(gp, device):
    """A layer with an edge list but no adapter stops the install, and the
    model is left as it was."""
    # First-party
    from neural_lam.sparse_attention import StaticEdgeAttention

    model, owners = original._graph_efm_fixture(device)
    parts = dist.get_world_size()
    owners = {
        key: torch.arange(value.numel()) % parts
        for key, value in owners.items()
    }
    model.unsupported = StaticEdgeAttention(
        model.m2m_edge_index[0].cpu(), 6, 2
    ).to(device=device, dtype=torch.float64)
    for mode in ("assembled", "owner_valid", "sharded"):
        try:
            gp.install_graph_parallel(model, owners, mode=mode)
        except NotImplementedError as error:
            if "StaticEdgeAttention" not in str(error):
                raise AssertionError(f"Unexpected message: {error}") from error
        else:
            raise AssertionError("StaticEdgeAttention must be refused")
        if any(
            isinstance(module, gp.ReceiverOwnedLayer)
            for module in model.modules()
        ):
            raise AssertionError("The refused install changed the model")


def _worker(rank, parts, rendezvous, backend, suite):
    torch.set_num_threads(1)
    device = torch.device("cpu")
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    elif backend == "filetest":
        helper = original._source_module(
            "attention_file_transport",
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
        if suite == "layers":
            for case in _cases(parts):
                original._check_one_layer(gp, case, device)
                for mode in ("owner_valid", "sharded"):
                    owner_valid._check_one_layer(gp, case, device, mode)
            _check_fixtures_hold_attention(device)
            for mode in ("assembled", "owner_valid", "sharded"):
                _check_all_layers_adapted(gp, device, mode)
            _check_unsupported_layer_is_refused(gp, device)
            return
        fixture = FIXTURES[suite]
        original._check_graph_efm(
            gp, device, optimizer_class=torch.optim.AdamW, fixture=fixture
        )
        for mode in ("owner_valid", "sharded"):
            owner_valid._check_graph_efm(
                gp, device, checkpoint=False, mode=mode, fixture=fixture
            )
            for policy in POLICIES[suite]:
                owner_valid._check_graph_efm(
                    gp, device, checkpoint=policy, mode=mode, fixture=fixture
                )
            for policy in HALO_CACHE_POLICIES[suite]:
                owner_valid._check_graph_efm(
                    gp,
                    device,
                    checkpoint=policy,
                    mode=mode,
                    halo_cache=True,
                    fixture=fixture,
                )
    finally:
        dist.destroy_process_group()


COUNTS = [
    int(value)
    for value in os.environ.get("NJORD_NWAY_COUNTS", "1,2,3,4").split(",")
]


@pytest.mark.parametrize("suite", ["layers", *FIXTURES])
@pytest.mark.parametrize("parts", COUNTS)
def test_attention_matches_the_serial_model(parts, suite):
    backend = os.environ.get(
        "NJORD_NWAY_BACKEND", os.environ.get("NJORD_TEST_BACKEND", "gloo")
    )
    if parts < 1 or backend not in ("gloo", "nccl", "filetest"):
        raise ValueError("Positive rank count and gloo/nccl/filetest required")
    if backend == "nccl" and (
        not dist.is_nccl_available() or torch.cuda.device_count() < parts
    ):
        pytest.fail(f"NCCL gate requires {parts} visible CUDA devices")
    with tempfile.TemporaryDirectory(prefix="njord-attention-") as directory:
        processes = mp.spawn(
            _worker,
            args=(parts, str(Path(directory) / "store"), backend, suite),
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
                    f"{parts}-rank {backend} attention gate ({suite}) "
                    "timed out"
                )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "--noconftest", "-q"]))
