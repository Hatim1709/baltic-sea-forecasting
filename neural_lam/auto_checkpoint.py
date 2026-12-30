"""``--ckpt_policy auto``: the fastest checkpoint policy that fits.

More stored values mean less recomputation, so the fastest policy is the one
that uses most memory and still fits. ``select_policy`` tries, in this order,

1. ``off``;
2. ``unroll`` without a checkpoint around the last forecast step, for
   rollouts of ``LONG_ROLLOUT`` steps or more: its memory does not grow with
   the rollout length, that of ``internal`` does (1 degree, 6 steps: 13.3
   against 25.9 GiB in the same time);
3. ``internal``;
4. ``latent+internal``, the smallest;

and takes the first whose predicted peak fits on every GPU of the launch.

How the peak is predicted
-------------------------
Running a policy to see whether it fits could run out of memory, and in a
graph-parallel run one rank out of memory leaves the others waiting in a halo
exchange. So only the smallest policy is run and measured, one forward and
backward pass, and the others are predicted from it:

    peak(X) = measured peak(smallest) + stored(X) - stored(smallest)

``stored`` is counted, not estimated from shapes: a forward pass runs with
hooks that add up the tensors autograd stores for backward and drop them, so
it needs hardly any memory. A checkpointed block is counted as what its
recomputation stores at the moment backward reaches it. The passes run the
model as it is trained, compiled layers and precision included, because both
change what is stored. Everything the policies have in common (weights,
gradients, working memory of a layer) is in the measured peak.

The prediction is of allocated memory. PyTorch's allocator reserves more than
that; ``RESERVED_PER_ALLOCATED`` covers it. AdamW's moments, allocated in the
first update, are added.

All ranks take the largest prediction and the smallest free memory of the
launch, so they choose alike. Weights, gradients, optimizer state and random
number generators are left as they were.
"""

# Standard library
import contextlib
import os
import random

# Third-party
import numpy as np
import torch
import torch.distributed as dist
from torch.multiprocessing.reductions import StorageWeakRef

# Local
from . import checkpointing
from .sharded_adamw import ShardedAdamW

GIB = 2**30
# Rollout length from which "unroll" is tried before "internal"
LONG_ROLLOUT = 3
# Reserved over allocated memory at the peak: 1.18 to 1.23 measured, 1.06 with
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RESERVED_PER_ALLOCATED = 1.25
RESERVED_PER_ALLOCATED_EXPANDABLE = 1.10


def candidates(ar_steps, latent_split=True):
    """(policy, ckpt_unroll_steps) from the fastest to the smallest."""
    result = [("off", -1)]
    if ar_steps >= LONG_ROLLOUT:
        result.append(("unroll", ar_steps - 1))
    result.append(("internal", -1))
    result.append(
        ("latent+internal" if latent_split else "unroll+internal", -1)
    )
    return result


def _label(policy, unroll_steps):
    if unroll_steps < 0:
        return policy
    return f"{policy} (first {unroll_steps} steps)"


class _Block:
    """Tensors stored during one block: the whole pass or a checkpoint."""

    def __init__(self):
        self.storages = {}  # address -> weak reference
        self.stored = 0  # bytes stored directly in this block
        self.peak = 0  # largest amount backward finds stored at one time


class StoredMemory:
    """Counts what autograd stores for backward, without storing it.

    Use as a context manager around a forward pass; ``peak`` is the result
    in bytes. Backward visits blocks last to first and frees what it has
    used. When it recomputes a checkpointed block, everything stored before
    that block still exists and the block's own values are added:

        peak(block) = max(stored in it, max over inner blocks b of
                          stored before b + peak(b))
    """

    def __init__(self, exclude=()):
        # Weights, buffers and the batch exist whether stored or not
        self.excluded = {
            tensor.untyped_storage()._cdata for tensor in exclude
        }
        self.blocks = [_Block()]
        self.hooks = torch.autograd.graph.saved_tensors_hooks(
            self._store, self._unused
        )

    @property
    def peak(self):
        """Stored bytes at the peak of the backward pass"""
        return max(self.blocks[0].peak, self.blocks[0].stored)

    def _store(self, tensor):
        storage = tensor.untyped_storage()
        address = storage._cdata
        # A weak reference keeps the address from being used again, so equal
        # addresses are the same storage as long as it has not expired.
        if address not in self.excluded and not any(
            address in block.storages
            and not block.storages[address].expired()
            for block in self.blocks
        ):
            block = self.blocks[-1]
            block.storages[address] = StorageWeakRef(storage)
            block.stored += storage.nbytes()

    @staticmethod
    def _unused(_):
        raise RuntimeError("Backward cannot follow a counting pass")

    def run_block(self, func, *args):
        """Stands in for a checkpoint (``checkpointing.memory_counter``)."""
        outer = self.blocks[-1]
        for value in args:
            if isinstance(value, torch.Tensor):
                self._store(value)  # the checkpoint keeps its inputs
        self.blocks.append(_Block())
        try:
            return func(*args)
        finally:
            block = self.blocks.pop()
            outer.peak = max(
                outer.peak, outer.stored + max(block.peak, block.stored)
            )

    def __enter__(self):
        checkpointing.memory_counter = self
        self.hooks.__enter__()
        return self

    def __exit__(self, *error):
        checkpointing.memory_counter = None
        return self.hooks.__exit__(*error)


@contextlib.contextmanager
def _unchanged_random_state(device):
    states = (torch.get_rng_state(), random.getstate(), np.random.get_state())
    cuda = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    try:
        yield
    finally:
        torch.set_rng_state(states[0])
        random.setstate(states[1])
        np.random.set_state(states[2])
        if cuda is not None:
            torch.cuda.set_rng_state(cuda, device)


@contextlib.contextmanager
def _without_logging(model):
    """Drop what the training step logs, however it reaches the logger.

    On the class as well: the graph-parallel step calls the logger of the
    class (``graph_parallel.wrap_steps_for_training``).
    """
    owners = [type(model)]
    if "log_dict" in model.__dict__ or "log" in model.__dict__:
        owners.append(model)
    replaced = []
    for owner in owners:
        for name in ("log", "log_dict"):
            replaced.append((owner, name, vars(owner).get(name)))
            setattr(owner, name, lambda *args, **kwargs: None)
    try:
        yield
    finally:
        for owner, name, previous in replaced:
            if previous is None:
                delattr(owner, name)
            else:
                setattr(owner, name, previous)


def _missing_optimizer_state(optimizer):
    """Bytes the first update will allocate for the optimizer's state."""
    if optimizer is None:
        return 0
    parameters = [
        parameter
        for group in optimizer.param_groups
        for parameter in group["params"]
        if parameter.requires_grad
    ]
    if isinstance(optimizer, ShardedAdamW):
        if optimizer.has_state:
            return 0
        size = dist.get_world_size() if dist.is_initialized() else 1
        return 2 * sum(p.nbytes for p in parameters) // size
    # Two moments; SOAP also keeps two square matrices per side of a weight
    copies = 2 if isinstance(optimizer, torch.optim.AdamW) else 6
    return copies * sum(
        p.nbytes for p in parameters if not optimizer.state.get(p)
    )


def _largest(values, device):
    """Element-wise maximum over all ranks of the launch"""
    tensor = torch.tensor(values, dtype=torch.float64, device=device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return tensor.tolist()


def _apply(model, policy, unroll_steps, ar_steps):
    model.ckpt_policy = policy
    model.ckpt_unroll_steps = unroll_steps
    model.update_checkpointing(ar_steps)


def reserved_per_allocated():
    """Allocator overhead to plan for"""
    settings = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    if "expandable_segments:True" in settings.replace(" ", ""):
        return RESERVED_PER_ALLOCATED_EXPANDABLE
    return RESERVED_PER_ALLOCATED


def count_stored(model, run_loss, ar_steps, batch=()):
    """Bytes stored for backward, at the peak, for every candidate policy.

    One forward pass each, which keeps none of the counted tensors. Returns
    ``{(policy, unroll steps): bytes}`` from the fastest to the smallest
    policy and leaves the model with the smallest.
    """
    exclude = [*model.parameters(), *model.buffers(), *batch]
    stored = {}
    for option in candidates(ar_steps, model.supports_latent_split):
        _apply(model, *option, ar_steps)
        with StoredMemory(exclude) as counter:
            loss = run_loss()
        del loss
        stored[option] = counter.peak
    return stored


def predict_peaks(model, run_loss, ar_steps, optimizer=None, batch=()):
    """Peak allocated bytes on this rank's GPU for every candidate policy.

    Returns ``{(policy, unroll steps): bytes}`` and leaves the model with the
    smallest policy. Arguments as for ``select_policy``.
    """
    device = next(model.parameters()).device
    parameters = [p for p in model.parameters() if p.requires_grad]
    smallest = candidates(ar_steps, model.supports_latent_split)[-1]

    # Real passes first: they compile the layers, which must not happen while
    # the hooks of the counting passes are active. Compiling itself takes
    # memory once, so the second pass is the one to measure.
    _apply(model, *smallest, ar_steps)
    for _ in range(2):
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        loss = run_loss()
        # Not backward(): the gradients stay out of .grad, and the hooks of
        # DistributedDataParallel do not fire
        gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
        measured = torch.cuda.max_memory_allocated(device)
        del loss, gradients

    stored = count_stored(model, run_loss, ar_steps, batch)
    common = (
        measured - stored[smallest] + _missing_optimizer_state(optimizer)
    )
    return {option: common + value for option, value in stored.items()}


def fastest_fitting(peaks, available, overhead):
    """The first policy whose peak fits, and whether one does.

    peaks: ``{policy: allocated bytes}`` from the fastest to the smallest
    available: bytes this process can reserve on the GPU
    overhead: reserved over allocated bytes
    """
    for option, peak in peaks.items():
        if peak * overhead <= available:
            return option, True
    return option, False


def select_policy(model, run_loss, ar_steps, optimizer=None, batch=()):
    """Choose and apply the fastest policy that fits; the same on all ranks.

    model: in training mode, on its device, as it will be trained (compiled,
        graph-parallel runtime installed)
    run_loss: function without arguments that runs one training step on a
        representative batch and returns the loss, under the precision used
        in training
    ar_steps: number of forecast steps of that batch
    optimizer: to add the state it has not allocated yet
    batch: tensors of the batch, which exist anyway

    Collective: every rank of the launch must call it. Afterwards
    ``model.ckpt_policy`` and ``model.ckpt_unroll_steps`` hold the choice and
    ``model.ckpt_policy_requested`` is "auto". Returns a record of the choice
    that can be written as JSON.
    """
    device = next(model.parameters()).device
    options = candidates(ar_steps, model.supports_latent_split)
    record = {"requested": "auto", "ar_steps": ar_steps}
    if device.type != "cuda":
        chosen = options[0]
        reason = "no GPU memory limit on this device"
    else:
        with _unchanged_random_state(device), _without_logging(model):
            peaks = predict_peaks(model, run_loss, ar_steps, optimizer, batch)
        torch.cuda.empty_cache()
        available = (
            torch.cuda.mem_get_info(device)[0]
            + torch.cuda.memory_reserved(device)
        )
        values = _largest(
            [-available] + [peaks[option] for option in options], device
        )
        available, peaks = -values[0], dict(zip(options, values[1:]))
        overhead = reserved_per_allocated()
        chosen, fits = fastest_fitting(peaks, available, overhead)
        record.update(
            available_gib=available / GIB,
            reserved_per_allocated=overhead,
            predicted_peak_gib={
                _label(*option): peaks[option] / GIB for option in options
            },
            fits=fits,
        )
        reason = (
            "predicted peak "
            + ", ".join(
                f"{_label(*option)} {peaks[option] / GIB:.1f}"
                for option in options
            )
            + f" GiB, times {overhead} for the allocator, of "
            f"{available / GIB:.1f} GiB"
        )
        if not fits:
            reason += "; NONE FITS, the smallest is tried"
    _apply(model, *chosen, ar_steps)
    model.ckpt_policy_requested = "auto"
    checkpointing.reset_counts()
    record.update(ckpt_policy=chosen[0], ckpt_unroll_steps=chosen[1])
    if not (dist.is_available() and dist.is_initialized() and dist.get_rank()):
        print(
            f"[ckpt_policy auto] {_label(*chosen)} for {ar_steps} forecast "
            f"step(s): {reason}",
            flush=True,
        )
    return record


def _tensors(value):
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (tuple, list)):
        return [tensor for item in value for tensor in _tensors(item)]
    return []


def selection_callback():
    """A Lightning callback: choose at the first update of every fit.

    Each training phase is a fit of its own, so a phase with a longer
    rollout or a CRPS term gets its own choice.
    """
    # Third-party
    import pytorch_lightning as pl

    class SelectCheckpointPolicy(pl.Callback):
        """Runs ``select_policy`` on the first batch of a fit."""

        def __init__(self):
            self.pending = False
            self.record = None

        def on_train_start(self, trainer, pl_module):
            self.pending = pl_module.ckpt_policy_requested == "auto"

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            if not self.pending:
                return
            self.pending = False

            def run_loss():
                with trainer.precision_plugin.train_step_context():
                    output = pl_module.training_step(batch)
                return output["loss"] if isinstance(output, dict) else output

            self.record = select_policy(
                pl_module,
                run_loss,
                ar_steps=trainer.datamodule.ar_steps_train,
                optimizer=trainer.optimizers[0],
                batch=_tensors(batch),
            )

    return SelectCheckpointPolicy()
