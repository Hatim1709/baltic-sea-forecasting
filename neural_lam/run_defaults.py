"""Fill in the options that depend on the launch: one tuned default each.

On the command line these options are left open ("auto") and mean the fastest
measured configuration for the hardware of the launch:

=========================  ==================================================
``--graph_parallel_gpus``  all GPUs of the launch: the graph is split over
                           them and every update trains on one batch
``--optimizer_sharding``   ``zero1`` if the graph is split over several GPUs
``--compile_layers``       on, on a GPU
``--ckpt_policy``          the fastest policy that fits, see
                           ``auto_checkpoint.py``
``--n_example_pred``       0 if the graph is split (no process holds a whole
                           field to plot), else 1
=========================  ==================================================

They were measured on GraphEFM training and apply to it only. Evaluation and
the other models run as they did before: data-parallel, without compiled
layers. Every option can be set explicitly, which is what tests and debugging
use: ``--graph_parallel_gpus 0``, ``--optimizer_sharding none``,
``--no-compile_layers``, ``--ckpt_policy off``.
"""

# Standard library
import os
import shlex
import shutil
from argparse import ArgumentTypeError
from pathlib import Path

# Third-party
import torch

# Local
from . import checkpointing
from .attention_sites import SITE_CHOICES
from .sparse_attention import INTRA_LAYER_TYPES

SAME_LEVEL_SITES = tuple(s for s in SITE_CHOICES if s.endswith(".intra"))
REMOVED_ZERO2 = (
    "zero2 was removed: it saved about 1 GiB more than zero1, and the "
    "largest measured model (hidden_dim 3072) fits without it. Use zero1. "
    "The branch global-model still has zero2."
)


def optimizer_sharding(value):
    """argparse type of --optimizer_sharding"""
    if value == "zero2":
        raise ArgumentTypeError(REMOVED_ZERO2)
    return value


def ckpt_policy(value):
    """argparse type of --ckpt_policy"""
    try:
        return checkpointing.check_policy(value)
    except ValueError as error:
        raise ArgumentTypeError(str(error)) from error


def attention_site(value):
    """argparse type of --attention_sites: within a mesh level only"""
    if value in SAME_LEVEL_SITES:
        return value
    if value in SITE_CHOICES:
        raise ArgumentTypeError(
            f"attention at '{value}' was removed from training: with "
            "attention at all sites the forecasts were worse and the ensemble "
            f"lost its spread. Use {', '.join(SAME_LEVEL_SITES)}, or the "
            "branch global-model to repeat an older run"
        )
    raise ArgumentTypeError(
        f"unknown site '{value}' (choose from {', '.join(SAME_LEVEL_SITES)})"
    )


def attention_edge_mode(value):
    """argparse type of --attention_edge_mode"""
    if value == "bias":
        raise ArgumentTypeError(
            "'bias' was removed from training: only 'key_value' was compared "
            "with the original layers within a mesh level. The branch "
            "global-model still has it"
        )
    if value != "key_value":
        raise ArgumentTypeError(f"must be 'key_value', got '{value}'")
    return value


def decoder_intra_layer(value):
    """argparse type of --decoder_intra_layer"""
    if value == "attention":
        raise ArgumentTypeError(
            "'attention' was removed here: use --attention_sites "
            "decoder.intra, which also works on several GPUs. The branch "
            "global-model still has the old layer"
        )
    if value not in INTRA_LAYER_TYPES:
        raise ArgumentTypeError(
            "must be 'interaction' or 'interaction_static_edges', "
            f"got '{value}'"
        )
    return value


def graph_parallel_mode(value):
    """argparse type of --graph_parallel_mode"""
    # Imported here: the module needs the graph layers
    # pylint: disable-next=import-outside-toplevel
    from .graph_parallel import check_mode

    try:
        check_mode(value)
    except ValueError as error:
        raise ArgumentTypeError(str(error)) from error
    return value


def launch_size(args):
    """Number of GPU processes the trainer of this launch will have."""
    if not torch.cuda.is_available():
        return 1
    per_node = (
        torch.cuda.device_count()
        if args.devices == ["auto"]
        else len(args.devices)
    )
    return max(per_node, 1) * args.num_nodes


def resolve(args, gpus):
    """Replace every open option of ``args`` in place; returns ``args``.

    gpus: ``launch_size(args)``; 1 on a machine without a GPU
    """
    tuned = args.model == "graph_efm" and not args.eval
    if args.graph_parallel_gpus is None:
        # --train_distr_crps spreads ensemble members over the GPUs instead
        split = tuned and gpus > 1 and not args.train_distr_crps
        args.graph_parallel_gpus = gpus if split else 0
        if split:
            print(
                f"[defaults] The graph is split over the {gpus} GPUs of this "
                "launch: every update trains on one batch of --batch_size "
                f"samples. --graph_parallel_gpus 0 trains on {gpus} batches "
                "per update instead (data-parallel)."
            )
    if args.optimizer_sharding == "auto":
        several = max(gpus, args.graph_parallel_gpus) > 1
        args.optimizer_sharding = (
            "zero1"
            if args.graph_parallel_gpus
            and several
            and args.optimizer == "adamw"
            else "none"
        )
    if args.compile_layers is None:
        args.compile_layers = tuned and torch.cuda.is_available()
    elif args.compile_layers and not torch.cuda.is_available():
        raise SystemExit(
            "ERROR: --compile_layers needs a GPU. On a CPU torch 2.6 compiles "
            "the sum over the edges of a receiver to wrong values, without an "
            "error. Leave the option out, or pass --no-compile_layers."
        )
    if args.n_example_pred is None:
        args.n_example_pred = 0 if args.graph_parallel_gpus else 1
    elif args.n_example_pred and args.graph_parallel_gpus:
        raise SystemExit(
            f"ERROR: --n_example_pred {args.n_example_pred}: example plots "
            "need whole fields, but the graph is split over "
            f"{args.graph_parallel_gpus} GPUs and no process holds one. Pass "
            "--n_example_pred 0, or --graph_parallel_gpus 0 to train "
            "data-parallel."
        )
    return args


def default_plan(graph_dir, parts):
    """Where a run looks for its owner plan without --graph_parallel_plan"""
    return Path(graph_dir) / "plans" / f"n{parts}" / "owners.pt"


def resolve_plan(args, graph_dir):
    """Set args.graph_parallel_plan; clear message if there is no plan."""
    parts = args.graph_parallel_gpus
    if not parts or args.graph_parallel_plan:
        return args
    plan = default_plan(graph_dir, parts)
    if not plan.is_file():
        raise SystemExit(
            f"ERROR: splitting the graph over {parts} GPUs needs an owner "
            f"plan, and there is none at {plan}. Either create it with the "
            "partition planner (see docs/graph_parallel.md) or name another "
            "with --graph_parallel_plan; or train data-parallel, with one "
            "batch per GPU, with --graph_parallel_gpus 0."
        )
    args.graph_parallel_plan = str(plan)
    return args


def check_compiler(environ=None):
    """Raise if torch.compile would not find a C or C++ compiler.

    Without this check the first update fails, minutes into the run, with an
    error from inside the code generator.
    """
    environ = os.environ if environ is None else environ
    for name, candidates in (
        ("CC", ("gcc", "clang", "cc")),
        ("CXX", ("g++", "clang++", "c++")),
    ):
        chosen = shlex.split(environ.get(name, ""))[:1]
        if any(shutil.which(program) for program in chosen or candidates):
            continue
        found = f"{name}={environ[name]}" if chosen else f"no {name}"
        raise RuntimeError(
            f"--compile_layers (on by default on a GPU) needs a compiler, but "
            f"{found} was found. Set CC and CXX to existing compilers, for "
            "example CC=/usr/bin/gcc CXX=/usr/bin/g++, or pass "
            "--no-compile_layers."
        )
