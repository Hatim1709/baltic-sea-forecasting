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
  Checkpointing the LAST forecast step is wasted work: backward starts with
  that step, so its stored values would be used and freed at once, and the
  peak stays the same; only the forward pass is run twice for nothing.
  ``--ckpt_unroll_steps T-1`` skips it (measured on A100: 7 % faster at T=6,
  22 % at T=2, same memory), and ``auto`` never checkpoints it.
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
  ``PropagationNet``, ``FlexibleNet`` and the attention layers of
  ``--attention_sites``, ``BipartiteEdgeAttention``). Only the inputs/outputs
  of each layer are kept, so the peak is the size of ONE layer's internals,
  at the price of one extra forward pass.

Policies (the value of ``--ckpt_policy``)
-----------------------------------------
``auto``             The default: the fastest policy that fits into the GPU's
                     memory. ``auto_checkpoint.py`` chooses it at the first
                     update of every training phase, for models with a latent
                     split (GraphEFM); until then the policy with the smallest
                     memory applies. Other models use step-level checkpointing
                     when more than one step is unrolled.
``off``              No checkpointing at all (even for multi-step rollouts).
``unroll``           Step-level checkpointing, also for 1-step phases.
``internal``         Per-GNN-layer checkpointing only.
``unroll+internal``  Both, nested. The forward pass is recomputed twice.
``latent``           Step-level checkpointing with the two-block latent cut
                     (see above). Same recomputation as ``unroll``, lower peak.
``latent+internal``  Latent cut with per-layer checkpoints nested inside. The
                     smallest memory, but the forward pass is recomputed
                     twice, so the slowest.

``selective``, ``unroll+selective`` and ``latent+selective`` were removed: they
were never the best choice in any measured setting, and their layers cannot be
compiled.

Checkpointing is only ever active while training with gradients enabled, never
in evaluation or under ``torch.no_grad()``.
"""

# Third-party
import torch
import torch.utils.checkpoint

# policy -> (step-level checkpointing, per-layer checkpointing)
_FIXED_POLICIES = {
    "off": (False, False),
    "unroll": (True, False),
    "internal": (False, True),
    "unroll+internal": (True, True),
    # The latent cut is step-level checkpointing with two blocks per step, so
    # the first switch is True as for "unroll"; uses_latent_split tells the
    # model to cut the step.
    "latent": (True, False),
    "latent+internal": (True, True),
}
CKPT_POLICIES = ("auto", *_FIXED_POLICIES)
REMOVED_POLICIES = ("selective", "unroll+selective", "latent+selective")


def check_policy(policy):
    """Return the policy name if it exists, else raise ValueError."""
    if policy in REMOVED_POLICIES:
        raise ValueError(
            f"The checkpoint policy '{policy}' was removed: it was never the "
            "best choice in the measurements and cannot be compiled. Use "
            "'auto', which picks the fastest policy that fits into the GPU's "
            "memory. The branch global-model still has the old policies."
        )
    if policy not in CKPT_POLICIES:
        raise ValueError(
            f"Unknown checkpoint policy '{policy}', choose from "
            f"{', '.join(CKPT_POLICIES)}"
        )
    return policy


def policy_flags(policy):
    """
    Translate the name of a concrete policy (not "auto") into two switches.

    Returns:
    (unroll, internal): step-level switch and per-layer switch
    """
    if check_policy(policy) == "auto":
        raise ValueError("'auto' has no switches before a policy is chosen")
    return _FIXED_POLICIES[policy]


def policy_before_choice(ar_steps_train, latent_split, force_unroll=False):
    """
    What "auto" applies until (or unless) auto_checkpoint chooses a policy.

    With a latent split: the policy with the smallest memory, so that nothing
    that fits at all runs out of memory before the choice. Other models, for
    which no choice is made: step-level checkpointing if more than one step
    is unrolled, since stored activations then scale with the step count.
    """
    if latent_split:
        return "latent+internal"
    return "unroll" if force_unroll or ar_steps_train > 1 else "off"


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


# Set by auto_checkpoint while it counts the memory of a policy: an object
# whose ``run_block(func, *args)`` replaces the checkpoint. None otherwise.
memory_counter = None


def _run_block(func, *args):
    """func(*args) as a checkpointed block (non-reentrant, as PyTorch
    recommends): its internal values are recomputed from args in backward."""
    if memory_counter is not None:
        return memory_counter.run_block(func, *args)
    dtype = torch.get_default_dtype()

    def block(*inputs):
        # Lightning's --precision 64 changes the default data type for the
        # forward pass only. The recomputation needs it too: it decides the
        # type of new tensors, among them the marker of a nested checkpoint.
        current = torch.get_default_dtype()
        if current == dtype:
            return func(*inputs)
        torch.set_default_dtype(dtype)
        try:
            return func(*inputs)
        finally:
            torch.set_default_dtype(current)

    return torch.utils.checkpoint.checkpoint(block, *args, use_reentrant=False)


def run_step_block(func, *args):
    """
    Call func(*args) as one step-level checkpointed block and count it. The
    latent cut calls this twice per forecast step.
    """
    count_unroll_block()
    return _run_block(func, *args)


def run_checkpointed(func, *args):
    """Call func(*args), one GNN layer, as a checkpointed block."""
    _COUNTS["layer_blocks"] += 1
    return _run_block(func, *args)


def internal_active(module):
    """
    Whether a GNN layer should currently run as a checkpointed block.
    Needs the layer's own switch, training mode and recording of gradients
    (checkpointing would only add overhead in evaluation / no_grad).
    """
    return module.ckpt_inner and module.training and torch.is_grad_enabled()


def set_internal_checkpointing(root, enabled):
    """
    Switch per-layer checkpointing on or off for every GNN layer below `root`.

    Only the layer classes define the attribute ``ckpt_inner``, so this finds
    exactly those. Returns the number of layers that were switched.
    """
    count = 0
    for module in root.modules():
        if hasattr(module, "ckpt_inner"):
            module.ckpt_inner = bool(enabled)
            count += 1
    return count
