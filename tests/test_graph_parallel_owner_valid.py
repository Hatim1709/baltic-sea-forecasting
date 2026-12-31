"""Correctness gates for owner-valid graph-parallel execution.

Owner-valid mode removes the all-reduce that assembles every layer output on
every rank. A rank then holds correct values only on the rows it owns, sums
the objective over owned rows, and backpropagates its own partial loss.
Sharded mode additionally stores only the owned rows. These gates compare
both against the unmodified serial layers and the serial GraphEFM objective
in float64:

* layer outputs (after an explicit gather); in owner-valid mode every row a
  rank does not own is NaN on input, so any read of a non-owned row fails;
* the sum of the per-rank losses;
* input gradients and parameter gradients (summed over ranks);
* parameters and optimizer state after repeated updates;
* the same with the real non-reentrant autoregressive checkpoint;
* zero collectives inside forward and backward of the training step.

Default: CPU/Gloo. Set NJORD_NWAY_BACKEND=nccl and NJORD_NWAY_COUNTS=1,2,3,4
on an allocation with enough visible GPUs for the CUDA/NCCL version.
"""

# Standard library
import ast
import importlib
import copy
import os
import tempfile
import time
from datetime import timedelta
from pathlib import Path
from types import MethodType

# Third-party
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

if __package__:
    # Local
    from . import test_graph_parallel as original
    from . import test_graph_parallel_nway as nway
else:
    # Third-party
    import test_graph_parallel as original
    import test_graph_parallel_nway as nway


def _poison(leaf, owned):
    """Keep owned rows (dimension -2) and replace every other row by NaN."""
    keep = owned.to(leaf.device).unsqueeze(-1)
    return torch.where(keep, leaf, torch.full_like(leaf, float("nan")))


def _assert_owner_valid(actual, expected, owner, label, gp):
    """Owned rows are exact, the rest is exactly zero, the gather is global."""
    owned = gp.owned_row_mask(owner).to(actual.device)
    if actual.shape != expected.shape:
        raise AssertionError(f"{label}: shape changed")
    if actual[..., ~owned, :].count_nonzero():
        raise AssertionError(f"{label}: a non-owned row is not zero")
    original._assert_close(
        actual[..., owned, :], expected[..., owned, :], f"{label} owned rows"
    )
    original._assert_close(
        gp.gather_owned(actual, owner), expected, f"{label} gathered"
    )


def _check_one_layer(gp, case, device, mode):
    torch.manual_seed(case.get("seed", 31))
    edge_index = original._edge_tensor(case["pairs"], device)
    sender_owner = torch.tensor(case["send_owner"], dtype=torch.long)
    receiver_owner = torch.tensor(case["recv_owner"], dtype=torch.long)
    edge_owner = receiver_owner[edge_index[1].cpu()]
    send_dim, rec_dim, edge_dim = case.get("dims", (4, 4, 4))
    layer = original._build_layer(case, edge_index, len(receiver_owner))
    # An attention layer hands back the edge tensor it was given, on all
    # rows: in owner-valid mode the rows of other ranks keep their input
    # value (NaN here) instead of zero, and only owned rows are defined.
    passes_edges = case["kind"] == "attention" and case["return_edges"]
    layer = layer.to(device=device, dtype=torch.float64)
    reference = copy.deepcopy(layer)
    parallel = gp.ReceiverOwnedLayer(
        layer, edge_index, sender_owner, receiver_owner, mode=mode
    ).to(device)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.017)
    parallel_optimizer = torch.optim.SGD(parallel.parameters(), lr=0.017)
    input_owners = (sender_owner, receiver_owner, edge_owner)
    output_owners = (receiver_owner, edge_owner)

    for step in range(3):
        torch.manual_seed(401 + step)
        leaves = [
            original._leaf(
                (2, len(sender_owner), send_dim), device, noncontiguous=True
            ),
            original._leaf((2, len(receiver_owner), rec_dim), device),
            original._leaf((2, edge_index.shape[1], edge_dim), device),
        ]
        reference_inputs = [
            value.detach().clone().requires_grad_() for value in leaves
        ]
        reference_optimizer.zero_grad(set_to_none=True)
        parallel_optimizer.zero_grad(set_to_none=True)
        expected = reference(*reference_inputs)
        if mode == "sharded":
            # Owned rows only, in increasing global order
            actual = parallel(
                *(
                    leaf.index_select(
                        -2, torch.where(gp.owned_row_mask(owner))[0].to(device)
                    )
                    for leaf, owner in zip(leaves, input_owners)
                )
            )
        else:
            actual = parallel(
                *(
                    _poison(leaf, gp.owned_row_mask(owner))
                    for leaf, owner in zip(leaves, input_owners)
                )
            )
            if passes_edges:
                # The caller restricts reductions to owned rows
                # (mask_owned_reductions in the model); do so for the probe.
                nodes, edges = actual
                keep = gp.owned_row_mask(edge_owner).to(device).unsqueeze(-1)
                actual = (
                    nodes,
                    torch.where(keep, edges, torch.zeros_like(edges)),
                )
        for index, (left, right) in enumerate(
            zip(
                original._tuple_output(actual), original._tuple_output(expected)
            )
        ):
            label = f"{case['name']} output {index}, step {step}"
            if mode == "sharded":
                owned = gp.owned_row_mask(output_owners[index]).to(device)
                original._assert_close(
                    left, right[..., owned, :], f"{label} owned rows"
                )
                original._assert_close(
                    gp.gather_owned(left, output_owners[index]),
                    right,
                    f"{label} gathered",
                )
            else:
                _assert_owner_valid(
                    left, right, output_owners[index], label, gp
                )
        expected_loss = original._probe_loss(expected)
        if mode == "sharded":
            # The probe weights depend on the global row position: place
            # the owned rows differentiably before probing.
            placed = []
            for index, value in enumerate(original._tuple_output(actual)):
                owned = gp.owned_row_mask(output_owners[index]).to(device)
                shape = list(value.shape)
                shape[-2] = owned.numel()
                placed.append(
                    value.new_zeros(shape).index_copy(
                        -2, torch.where(owned)[0], value
                    )
                )
            actual_loss = original._probe_loss(tuple(placed))
        else:
            actual_loss = original._probe_loss(actual)
        original._assert_close(
            gp.sum_over_ranks(actual_loss),
            expected_loss,
            f"{case['name']} summed partial loss",
        )
        expected_loss.backward()
        # The partial loss itself: no division by the number of ranks.
        actual_loss.backward()
        # Exercise the per-tensor path and several bucket sizes.
        gp.sum_parameter_gradients(
            parallel, bucket_bytes=(64 * 2**20, 0, 96)[step]
        )
        for index, (left, right) in enumerate(zip(leaves, reference_inputs)):
            original._compare_input_gradients(
                left, right, f"{case['name']} input {index}"
            )
        original._compare_parameters(
            parallel, reference, case["name"], gradients=True
        )
        reference_optimizer.step()
        parallel_optimizer.step()
        original._compare_parameters(parallel, reference, case["name"])


def _real_checkpoint_method():
    """The actual ARModel.unroll_ckpt_func, without importing datastores."""
    # Third-party
    import torch.utils.checkpoint  # noqa: F401

    source = original.ROOT / "neural_lam/models/ar_model.py"
    tree = ast.parse(source.read_text())
    model_class = next(
        node for node in tree.body if getattr(node, "name", None) == "ARModel"
    )
    method = next(
        node
        for node in model_class.body
        if getattr(node, "name", None) == "unroll_ckpt_func"
    )
    namespace = {"torch": torch}
    exec(  # pylint: disable=exec-used
        compile(
            ast.Module(body=[method], type_ignores=[]), str(source), "exec"
        ),
        namespace,
    )
    return namespace["unroll_ckpt_func"]


def _capture(model):
    captured = []

    def hook(kind):
        def capture(module, args, output):
            if isinstance(output, torch.distributions.Normal):
                values = (output.loc, output.scale)
            else:
                values = original._tuple_output(output)
            captured.append(
                (kind, tuple(value.detach().clone() for value in values))
            )

        return capture

    model.encoder.register_forward_hook(hook("latent"))
    model.prior_model.register_forward_hook(hook("latent"))
    model.decoder.register_forward_hook(hook("grid"))
    return captured


class _CollectiveCounter:
    """Count all-reduce calls issued while the block is active."""

    def __enter__(self):
        self.count = 0
        self._original = dist.all_reduce

        def counting(*args, **kwargs):
            self.count += 1
            return self._original(*args, **kwargs)

        dist.all_reduce = counting
        return self

    def __exit__(self, *error):
        dist.all_reduce = self._original


class _HaloCounter:
    """Count halo exchanges (forward and backward) while the block is active."""

    def __init__(self, gp):
        self.gp = gp

    def __enter__(self):
        self.count = 0
        self._original = self.gp._exchange

        def counting(*args, **kwargs):
            self.count += 1
            return self._original(*args, **kwargs)

        self.gp._exchange = counting
        return self

    def __exit__(self, *error):
        self.gp._exchange = self._original


def _check_graph_efm(
    gp, device, checkpoint, mode, halo_cache=False, fixture=None
):
    """checkpoint: False, or a --ckpt_policy ("unroll", "internal",
    "unroll+internal", "selective", "latent", ...). The serial reference
    always uses "unroll" (whole forecast steps).
    halo_cache: the recomputation of a checkpointed step block replays the
    halo rows of its forward pass (graph_parallel.record_and_replay_halos).
    fixture: keyword arguments of the fixture (attention sites)."""
    checkpointing = importlib.import_module("neural_lam.checkpointing")
    torch.manual_seed(812)
    parallel, owners = original._graph_efm_fixture(device, **(fixture or {}))
    parts = dist.get_world_size()
    if parts != 2:
        owners = {
            name: torch.arange(value.numel()) % parts
            for name, value in owners.items()
        }
    if checkpoint:
        parallel.grad_checkpointing = True
        parallel.unroll_ckpt_func = MethodType(
            _real_checkpoint_method(), parallel
        )
    reference = copy.deepcopy(parallel)
    if checkpoint:
        original.set_policy(reference, "unroll")
        original.set_policy(parallel, checkpoint)
    original_parameters = list(parallel.parameters())
    counts = gp.install_graph_parallel(parallel, owners, mode=mode)
    parallel.halo_cache = halo_cache
    if not counts or any(count == 0 for count in counts.values()):
        raise AssertionError(f"A GraphEFM relation was not adapted: {counts}")
    if {id(value) for value in original_parameters} != {
        id(value) for value in parallel.parameters()
    }:
        raise AssertionError("Installation replaced or dropped parameters")
    rank = dist.get_rank()
    grid_owned = owners["grid"] == rank
    if mode == "sharded":
        if not torch.equal(
            parallel.loss_mask.cpu(), reference.loss_mask.cpu()[grid_owned]
        ) or not torch.equal(
            parallel.grid_static_features.cpu(),
            reference.grid_static_features.cpu()[grid_owned],
        ):
            raise AssertionError("Grid buffers were not sliced to owned rows")
    elif not torch.equal(
        parallel.loss_mask.cpu(),
        reference.loss_mask.cpu() * grid_owned.unsqueeze(-1),
    ) or not torch.equal(parallel.full_loss_mask, reference.loss_mask):
        raise AssertionError("Grid loss mask was not restricted to owned rows")
    capture_owner = {"latent": owners["mesh_1"], "grid": owners["grid"]}
    expected_outputs = _capture(reference)
    actual_outputs = _capture(parallel)
    expected_optimizer = torch.optim.AdamW(reference.parameters(), lr=0.0007)
    actual_optimizer = torch.optim.AdamW(parallel.parameters(), lr=0.0007)

    for step in range(2):
        torch.manual_seed(901 + step)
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
        expected_outputs.clear()
        actual_outputs.clear()
        torch.manual_seed(1101 + step)
        expected_loss = reference.training_step(
            (*expected_inputs, empty, empty, None)
        )
        expected_forward = list(expected_outputs)
        torch.manual_seed(1101 + step)
        actual_batch = (*actual_inputs, empty, empty, None)
        if mode == "sharded":
            actual_batch = gp.shard_batch(parallel, actual_batch)
            if actual_batch[0].shape[-2] != int(grid_owned.sum()):
                raise AssertionError("Batch was not sliced to owned grid rows")
        with (
            _CollectiveCounter() as forward_collectives,
            _HaloCounter(gp) as forward_halos,
        ):
            actual_loss = parallel.training_step(actual_batch)
        actual_forward = list(actual_outputs)
        if len(actual_forward) != 6 or len(expected_forward) != 6:
            raise AssertionError(
                "Expected encoder, prior and decoder at both forecast steps"
            )
        for index, ((kind, actual), (_, expected)) in enumerate(
            zip(actual_forward, expected_forward)
        ):
            for left, right in zip(actual, expected):
                # Row-local maps after the last layer make non-owned rows
                # nonzero (biases, residuals); only owned rows are defined.
                original._assert_close(
                    gp.gather_owned(left, capture_owner[kind]),
                    right,
                    f"GraphEFM module output {index}",
                )
        original._assert_close(
            gp.sum_over_ranks(actual_loss),
            expected_loss,
            "GraphEFM summed partial ELBO",
        )
        expected_loss.backward()
        with (
            _CollectiveCounter() as backward_collectives,
            _HaloCounter(gp) as backward_halos,
        ):
            actual_loss.backward()
        # Backward runs one halo exchange per forward one; recomputing a
        # checkpointed step block repeats its forward exchanges, while
        # per-layer checkpointing recomputes only behind the exchange. The
        # halo cache replays the block's received rows instead.
        step_level, layers = (
            checkpointing.policy_flags(checkpoint, False, 2)
            if checkpoint
            else (False, False)
        )
        recomputes_exchanges = step_level and not halo_cache
        repeats = 2 if recomputes_exchanges else 1
        if backward_halos.count != repeats * forward_halos.count:
            raise AssertionError(
                f"Checkpoint {checkpoint}, halo cache {halo_cache}: "
                f"{forward_halos.count} forward and "
                f"{backward_halos.count} backward halo exchanges"
            )
        switches = [
            module.ckpt_inner
            for module in parallel.modules()
            if hasattr(module, "ckpt_inner")
        ]
        if not switches or any(value != layers for value in switches):
            raise AssertionError(
                f"Policy {checkpoint}: graph layer switches {set(switches)}"
            )
        if forward_collectives.count or backward_collectives.count:
            raise AssertionError(
                "Owner-valid training step issued a collective: "
                f"{forward_collectives.count} forward, "
                f"{backward_collectives.count} backward"
            )
        with _CollectiveCounter() as gradient_collectives:
            gp.sum_parameter_gradients(parallel)
        if gradient_collectives.count != 2:
            raise AssertionError(
                "Expected one flag and one bucket collective, got "
                f"{gradient_collectives.count}"
            )
        for index, (actual, expected) in enumerate(
            zip(actual_inputs, expected_inputs)
        ):
            original._compare_input_gradients(
                actual, expected, f"GraphEFM input {index}"
            )
        original._compare_parameters(
            parallel, reference, "GraphEFM", gradients=True
        )
        expected_optimizer.step()
        actual_optimizer.step()
        original._compare_parameters(parallel, reference, "GraphEFM")
        original._compare_optimizer_state(actual_optimizer, expected_optimizer)


def _check_guards(gp, device):
    """Double installation is rejected.

    The CRPS objective is accepted; tests/test_graph_parallel_validation.py
    compares it with the serial model.
    """
    model, owners = original._graph_efm_fixture(device)
    parts = dist.get_world_size()
    owners = {
        name: torch.arange(value.numel()) % parts
        for name, value in owners.items()
    }
    model.crps_weight = 0.5
    gp.mask_owned_reductions(model, owners)
    try:
        gp.mask_owned_reductions(model, owners)
    except ValueError:
        pass
    else:
        raise AssertionError("Second mask installation must be rejected")


def _worker(rank, parts, rendezvous, backend):
    torch.set_num_threads(1)
    device = torch.device("cpu")
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    elif backend == "filetest":
        helper = original._source_module(
            "owner_valid_file_transport",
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
            for case in nway._cases(parts):
                _check_one_layer(gp, case, device, mode)
        _check_guards(gp, device)
        for mode in ("owner_valid", "sharded"):
            _check_graph_efm(gp, device, checkpoint=False, mode=mode)
            for policy in (
                "unroll",
                "internal",
                "unroll+internal",
                "selective",
                "latent",
            ):
                _check_graph_efm(gp, device, checkpoint=policy, mode=mode)
            for policy in ("unroll", "unroll+internal", "latent"):
                _check_graph_efm(
                    gp, device, checkpoint=policy, mode=mode, halo_cache=True
                )
    finally:
        dist.destroy_process_group()


COUNTS = [
    int(value)
    for value in os.environ.get("NJORD_NWAY_COUNTS", "1,2,3,4").split(",")
]


@pytest.mark.parametrize("parts", COUNTS)
def test_owner_valid_layers_and_graph_efm(parts):
    backend = os.environ.get(
        "NJORD_NWAY_BACKEND", os.environ.get("NJORD_TEST_BACKEND", "gloo")
    )
    if parts < 1 or backend not in ("gloo", "nccl", "filetest"):
        raise ValueError("Positive rank count and gloo/nccl/filetest required")
    if backend == "nccl" and (
        not dist.is_nccl_available() or torch.cuda.device_count() < parts
    ):
        pytest.fail(f"NCCL gate requires {parts} visible CUDA devices")
    with tempfile.TemporaryDirectory(prefix="njord-owner-valid-") as directory:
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
                    f"{parts}-rank {backend} owner-valid gate timed out"
                )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "--noconftest", "-q"]))
