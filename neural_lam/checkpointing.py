"""
Configurable activation (gradient) checkpointing.

Background
----------
Training needs the intermediate values ("activations") of the forward pass to
compute gradients. Normally PyTorch keeps all of them in GPU memory until the
backward pass. *Checkpointing* keeps only the inputs of a chosen block, throws
the block's internal values away, and recomputes them during backward. This
saves memory and costs extra compute. It does not change the model's maths.

Where checkpoints can be placed
-------------------------------
* ``unroll``   -- around one whole forecast step (this existed before, see
  ``ARModel.unroll_ckpt_func``). The memory kept between steps is small, but
  while one step is recomputed all of its internal values exist at once.
  Remark (not implemented, behaviour unchanged): checkpointing the LAST
  forecast step is wasted work. Backward starts with that step, so its stored
  values would be used and freed at once, and the peak stays the same; only
  the forward pass is run twice for nothing. ``--ckpt_unroll_steps T-1`` skips
  it (measured on A100: 7 % faster at T=6, 22 % at T=2, same memory).
* ``latent``   -- like ``unroll``, but every forecast step is cut into TWO
  checkpointed blocks at the latent variable of GraphEFM: block 1 is the
  encoder (embeddings + encoder, ending in the mean and standard deviation of
  the latent distribution), block 2 is everything after it (decoder, prior,
  likelihood, KL). Only the small latent mean/std tensors pass between the
  blocks. Backward recomputes and frees one block at a time, so the peak is
  one block's internals instead of the whole step's. The extra price is that
  the embedding of the static graph features is computed in both blocks.
  Only models with a latent split (GraphEFM) support it.
* ``internal`` -- around every single GNN layer (``InteractionNet``,
  ``PropagationNet``, ``FlexibleNet``). Only the inputs/outputs of each layer
  are kept, so the peak is the size of ONE layer's internals, at the price of
  one extra forward pass.

Policies (the value of ``--ckpt_policy``)
-----------------------------------------
``auto``             Previous behaviour: step-level checkpointing when more
                     than one step is unrolled, or when ``--grad_checkpointing``
                     is given. No internal checkpoints. This is the default, so
                     nothing changes unless a policy is asked for.
``off``              No checkpointing at all (even for multi-step rollouts).
``unroll``           Step-level checkpointing, also for 1-step phases.
``internal``         Per-GNN-layer checkpointing only.
``unroll+internal``  Both, nested. Smallest memory, but the forward pass is
                     recomputed twice, so the slowest.
``latent``           Step-level checkpointing with the two-block latent cut
                     (see above). Same recomputation as ``unroll``, lower peak.
``latent+internal``  Latent cut with per-layer checkpoints nested inside.
``latent+selective`` Latent cut with selective layers nested inside.
``selective``        Like ``internal``, but with *selective* activation
                     checkpointing (SAC, PyTorch >= 2.5): inside each GNN layer
                     the outputs of the expensive matrix multiplications (the
                     Linear layers of the edge/node MLPs) are KEPT, and only
                     the cheap operations (gathering node values onto edges,
                     concatenation, SiLU, LayerNorm, summing over edges) are
                     recomputed. Less recompute time than ``internal``, more
                     memory.
``unroll+selective`` Step-level checkpointing with the selective layers nested.

Checkpointing is only ever active while training with gradients enabled, never
in evaluation or under ``torch.no_grad()``.
"""

# Standard library
import os
from functools import partial

# Third-party
import torch
import torch.utils.checkpoint
from torch.utils.checkpoint import (
    CheckpointPolicy,
    create_selective_checkpoint_contexts,
)

CKPT_POLICIES = (
    "auto",
    "off",
    "unroll",
    "internal",
    "unroll+internal",
    "selective",
    "unroll+selective",
    "latent",
    "latent+internal",
    "latent+selective",
)
# Value of a layer's ``ckpt_inner`` switch for selective checkpointing
# (plain True means ordinary full per-layer checkpointing)
SELECTIVE = "selective"

# policy -> (unroll checkpointing, internal checkpointing); "auto" is special
_FIXED_POLICIES = {
    "off": (False, False),
    "unroll": (True, False),
    "internal": (False, True),
    "unroll+internal": (True, True),
    "selective": (False, SELECTIVE),
    "unroll+selective": (True, SELECTIVE),
    # The latent cut is step-level checkpointing with two blocks per step, so
    # the first switch is True as for "unroll"; uses_latent_split tells the
    # model to cut the step.
    "latent": (True, False),
    "latent+internal": (True, True),
    "latent+selective": (True, SELECTIVE),
}


def policy_flags(policy, force_unroll, ar_steps_train):
    """
    Translate a policy name into two switches.

    policy: one of CKPT_POLICIES
    force_unroll: value of the older --grad_checkpointing flag (only used by
        the "auto" policy)
    ar_steps_train: number of unrolled steps in the current training phase

    Returns:
    (unroll, internal): step-level switch (bool) and per-layer switch (False,
    True for full layer checkpointing, or SELECTIVE)
    """
    if policy == "auto":
        return bool(force_unroll) or ar_steps_train > 1, False
    if policy not in _FIXED_POLICIES:
        raise ValueError(
            f"Unknown checkpoint policy '{policy}', choose from {CKPT_POLICIES}"
        )
    return _FIXED_POLICIES[policy]


# --compile_layers does not work with every checkpoint policy.
#   works:   off, unroll, internal, latent (torch 2.6, A100, 2026-12-24).
#            The CheckpointError that checkpointed policies gave under
#            DistributedDataParallel came from torch.compile's graph
#            splitting, see compile_layers.py.
#   only with --graph_parallel_gpus: unroll+internal, latent+internal. On one
#            GPU every update keeps memory (10 GiB per update at 0.25 degree,
#            width 256) until the run is out of memory; also without DDP,
#            without the inductor backend and in FP32, and a garbage collection
#            does not free it (Piora jobs 113274, 113353). In graph-parallel
#            training on 4 GPUs the peak is constant over 25 updates. The cause
#            is not known.
#   refused: every selective policy. The compiler backend failed with torch
#            2.8; with torch 2.6 training runs, but no sign of compiled
#            kernels was seen. Neither is analysed.
COMPILE_NESTED_OVERRIDE = "NJORD_ALLOW_COMPILE_NESTED"


def compile_conflict(
    policy, force_unroll=False, ar_steps_train=1, graph_parallel=False
):
    """
    Message (reason and fix) if --compile_layers is known not to work with
    this policy, else None. Setting NJORD_ALLOW_COMPILE_NESTED=1 switches the
    check off (used by benchmarks/compile_ckpt_check.sbatch to test it).
    """
    _, internal = policy_flags(policy, force_unroll, ar_steps_train)
    if os.environ.get(COMPILE_NESTED_OVERRIDE):
        return None
    if internal == SELECTIVE:
        why = (
            "selective checkpointing (SAC) and compiled layers: the compiler "
            "backend fails (measured with torch 2.8)"
        )
    elif policy in ("unroll+internal", "latent+internal") and (
        not graph_parallel
    ):
        why = (
            "nested checkpoints and compiled layers: without "
            "--graph_parallel_gpus every update keeps memory until the GPU is "
            "full (measured with torch 2.6)"
        )
    else:
        return None
    return (
        f"--compile_layers does not work with --ckpt_policy {policy}: {why}. "
        "Fix: drop --compile_layers for this policy, or use unroll, internal "
        "or latent, which work with it. To test it anyway set "
        f"{COMPILE_NESTED_OVERRIDE}=1."
    )


def uses_latent_split(policy):
    """Whether a policy cuts each checkpointed step in two at the latent"""
    return policy.startswith("latent")


def step_is_checkpointed(step, unroll_steps):
    """
    Whether forecast step ``step`` is a checkpointed block when step-level
    checkpointing is on. ``unroll_steps`` K: only steps 0..K-1 are
    checkpointed; -1 (or no step index) means every step.
    """
    return step is None or unroll_steps < 0 or step < unroll_steps


# Event counters, used by the benchmark to check that a policy really did
# what it claims (e.g. that a recomputation happened). They count Python-level
# events, cost nothing measurable and never affect results.
#   layer_calls   executions of a GNN layer's computation, including those
#                 repeated during backward (recomputation)
#   layer_blocks  per-layer checkpoint blocks started in a forward pass
#   unroll_blocks step-level checkpoint blocks started in a forward pass (one
#                 per checkpointed step; two per step with the latent cut)
_COUNTS = {"layer_calls": 0, "layer_blocks": 0, "unroll_blocks": 0}


def reset_counts():
    """Set all event counters to zero"""
    for key in _COUNTS:
        _COUNTS[key] = 0


def get_counts():
    """Return a copy of the event counters"""
    return dict(_COUNTS)


def count_layer_call():
    """Called each time a GNN layer's computation runs"""
    _COUNTS["layer_calls"] += 1


def count_unroll_block():
    """Called each time a forecast step is started as a checkpointed block"""
    _COUNTS["unroll_blocks"] += 1


def run_step_block(func, *args):
    """
    Call func(*args) as one step-level checkpointed block (non-reentrant, as
    in ARModel.unroll_ckpt_func) and count it. The latent cut calls this twice
    per forecast step.
    """
    count_unroll_block()
    return torch.utils.checkpoint.checkpoint(func, *args, use_reentrant=False)


def internal_active(module):
    """
    Whether a GNN layer should currently run as a checkpointed block.
    Needs the layer's own switch, training mode and recording of gradients
    (checkpointing would only add overhead in evaluation / no_grad).
    """
    return module.ckpt_inner and module.training and torch.is_grad_enabled()


# Operations whose results are kept (not recomputed) by selective
# checkpointing: the matrix multiplications behind every torch.nn.Linear. They
# dominate the compute of a GNN layer, while everything else (index gathers,
# concatenation, SiLU, LayerNorm, scatter-sum) is cheap to redo.
_aten = torch.ops.aten
SAVED_OPS = (_aten.mm.default, _aten.addmm.default, _aten.bmm.default)


def selective_policy(ctx, op, *args, **kwargs):
    """
    Decide per operation whether SAC keeps its result or recomputes it
    (this is the ``policy_fn`` of PyTorch's SAC API).
    """
    if op in SAVED_OPS:
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


def run_checkpointed(func, *args, selective=False):
    """
    Call func(*args) as a checkpointed block: its internal values are not kept
    for backward but recomputed from args when needed. The non-reentrant
    variant is used, as recommended by PyTorch and as in ARModel.

    selective: if True, use selective checkpointing: results of the
        operations in SAVED_OPS are kept, all others recomputed.
    """
    _COUNTS["layer_blocks"] += 1
    extra = {}
    if selective:
        extra["context_fn"] = partial(
            create_selective_checkpoint_contexts, selective_policy
        )
    return torch.utils.checkpoint.checkpoint(
        func, *args, use_reentrant=False, **extra
    )


def set_internal_checkpointing(root, enabled):
    """
    Switch per-layer checkpointing (off, on, or SELECTIVE) for every GNN layer
    below `root`.

    Only the layer classes define the attribute ``ckpt_inner``, so this finds
    exactly those. Returns the number of layers that were switched.
    """
    count = 0
    for module in root.modules():
        if hasattr(module, "ckpt_inner"):
            # False / True / SELECTIVE (see run_checkpointed)
            module.ckpt_inner = (
                SELECTIVE if enabled == SELECTIVE else bool(enabled)
            )
            count += 1
    return count
