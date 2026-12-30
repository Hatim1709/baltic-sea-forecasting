# Standard library
import inspect
import csv
import json
import random
import time
from argparse import SUPPRESS, ArgumentParser, BooleanOptionalAction

# Third-party
# for logging the model:
import numpy as np
import pytorch_lightning as pl
import torch
from lightning_fabric.utilities import seed
from loguru import logger

# Local
from . import checkpointing, run_defaults, utils
from .config import load_config_and_datastores
from .last_checkpoint import LastCheckpoint
from .models import (
    EDM,
    FM,
    SI,
    FlowMap,
    GraphCast,
    GraphCRPS,
    GraphDET,
    GraphEFM,
    GraphFM,
)
from .models.flow_map import add_flow_map_args
from .compile_layers import compile_layers
from .phase_lengths import phase_ends
from .profiling import StepProfiler
from .weather_dataset import WeatherDataModule
from .sparse_attention import INTRA_LAYER_TYPES
from .attention_sites import SITE_CHOICES
from .bipartite_attention import EDGE_MODES


MODELS = {
    "graphcast": GraphCast,
    "graph_fm": GraphFM,
    "graph_efm": GraphEFM,
    "graph_crps": GraphCRPS,
    "graph_det": GraphDET,
    "EDM": EDM,
    "FM": FM,
    "SI": SI,
    "FlowMap": FlowMap,
}

# Flow map training is split in parts, each launched as its own run (with
# --load pointing to the previous part), see the flow_map_* schedulers below:
# part name -> (objective, unroll steps (None = --ar_steps_train),
#               default warmup epochs)
FLOW_MAP_SCHEDULERS = {
    "flow_map_pretrain": ("map", 1, 1),
    "flow_map_finetune": ("map", 1, 5),
    "flow_map_crps": (None, None, 2),
}


# Checkpoints store args (argparse.Namespace) and config objects, which
# torch>=2.6 refuses to unpickle by default. Lightning >= 2.6 takes
# weights_only in fit/test; older versions (e.g. 2.5 in the Berzelius bsf
# env) do not accept the argument and load with weights_only=False.
_CKPT_LOAD_KWARGS = (
    {"weights_only": False}
    if "weights_only" in inspect.signature(pl.Trainer.fit).parameters
    else {}
)


# --checkpoint_granularity (before --ckpt_policy existed) -> policy. The old
# option acted only while step checkpointing was on (multi-step phases or
# --grad_checkpointing); the policies apply in every training phase.
LEGACY_GRANULARITY = {
    "step": "unroll",
    "layer": "internal",
    "both": "unroll+internal",
}


def resolve_legacy_options(args):
    """Map older options onto --ckpt_policy and --deterministic.

    Raises ValueError if an old and a new option are both given and
    disagree. Changes args in place and returns it.
    """
    granularity = getattr(args, "checkpoint_granularity", None)
    if granularity is not None:
        policy = LEGACY_GRANULARITY[granularity]
        if args.ckpt_policy not in (None, "auto", policy):
            raise ValueError(
                f"--checkpoint_granularity {granularity} (an older spelling "
                f"of --ckpt_policy {policy}) contradicts --ckpt_policy "
                f"{args.ckpt_policy}"
            )
        args.ckpt_policy = policy
    if args.grad_checkpointing:
        if args.ckpt_policy in (None, "auto"):
            args.ckpt_policy = "unroll"
        elif not checkpointing.policy_flags(args.ckpt_policy)[0]:
            raise ValueError(
                "--grad_checkpointing (checkpoint every unroll step) "
                f"contradicts --ckpt_policy {args.ckpt_policy}"
            )
    if getattr(args, "non_deterministic", False):
        args.deterministic = "off"
    return args


def _limit_batches(value):
    """--limit_*_batches for pl.Trainer: None (all), a fraction or a count"""
    if value is None:
        return None
    return int(value) if value > 1 else float(value)


def without_checkpoints(callbacks):
    """
    The callbacks that write no checkpoint (--no_checkpoints). Filters the base
    class, which LastCheckpoint shares with Lightning's ModelCheckpoint: a
    Trainer with enable_checkpointing=False refuses every subclass of it.
    """
    return [
        cb for cb in callbacks if not isinstance(cb, pl.callbacks.Checkpoint)
    ]


class StepMeasurements(pl.Callback):
    def __init__(self, warmup=5):
        self.warmup = warmup
        self.completed = 0
        self.csv_path = f"step-measurements-{time.time_ns()}.csv"

    def on_train_batch_start(self, trainer, model, batch, batch_idx):
        # Event counters (see checkpointing.py) restart for every update
        checkpointing.reset_counts()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.started = time.perf_counter()

    def on_train_batch_end(
        self, trainer, model, outputs, batch, batch_idx
    ):
        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - self.started

        allocated = torch.cuda.max_memory_allocated() / 2**20 if cuda else 0.0
        reserved = torch.cuda.max_memory_reserved() / 2**20 if cuda else 0.0

        self.completed += 1
        phase = "warmup" if self.completed <= self.warmup else "measured"

        print(
            f"\n{phase} step {self.completed}: "
            f"{elapsed * 1000:.1f} ms, "
            f"allocated={allocated:.1f} MiB, "
            f"reserved={reserved:.1f} MiB",
            flush=True,
        )
        # Everything below runs after the timer has stopped.
        # The columns after "checkpointing" were added for the checkpoint
        # policy benchmark and are only appended, so older readers of this
        # CSV are unaffected.
        counts = checkpointing.get_counts()
        loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
        loss = float(loss.detach()) if torch.is_tensor(loss) else ""
        internal = any(
            getattr(module, "ckpt_inner", False) for module in model.modules()
        )
        with open(self.csv_path, "a", newline="") as file:
            csv.writer(file).writerow([
                self.completed,
                phase,
                trainer.current_epoch + 1,
                elapsed * 1000,
                allocated,
                reserved,
                model.grad_checkpointing,
                getattr(model, "ckpt_policy", "auto"),
                internal,
                counts["layer_calls"],
                counts["layer_blocks"],
                counts["unroll_blocks"],
                loss,
            ])

    def on_train_start(self, trainer, model):
        with open(self.csv_path, "x", newline="") as file:
            csv.writer(file).writerow([
                "step", "phase", "epoch", "step_ms",
                "allocated_mib", "reserved_mib", "checkpointing",
                "ckpt_policy", "internal_ckpt", "layer_calls",
                "layer_blocks", "unroll_blocks", "loss",
            ])

        print(
            f"Gradient checkpointing active: {model.grad_checkpointing}",
            flush=True,
        )
        print(
            f"Checkpoint policy: {getattr(model, 'ckpt_policy', 'auto')}",
            flush=True,
        )
        print(f"Measurements CSV: {self.csv_path}", flush=True)



def build_parser():
    """Build the shared training parser without loading data or a model."""
    parser = ArgumentParser(
        description="Train or evaluate NeurWP models for LAM"
    )
    parser.add_argument(
        "--config_path",
        type=str,
        help="Path to the configuration for neural-lam",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="graphcast",
        help="Model architecture to train/evaluate (default: graphcast)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="random seed (default: 42)"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of workers in data loader (default: 4)",
    )
    parser.add_argument(
        "--num_nodes",
        type=int,
        default=1,
        help="Number of nodes to use in DDP (default: 1)",
    )
    parser.add_argument(
        "--devices",
        nargs="+",
        type=str,
        default=["auto"],
        help="Devices to use for training. Can be the string 'auto' or a list "
        "of integer id's corresponding to the desired devices, e.g. "
        "'--devices 0 1'. Note that this cannot be used with SLURM, instead "
        "set 'ntasks-per-node' in the slurm setup (default: auto)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=200,
        help="upper epoch limit (default: 200)",
    )
    parser.add_argument(
        "--batch_size", type=int, default=4, help="batch size (default: 4)"
    )
    parser.add_argument(
        "--load",
        type=str,
        help="Path to load model parameters from (default: None)",
    )
    parser.add_argument(
        "--restore_opt",
        action="store_true",
        help="If optimizer state should be restored with model "
        "(default: false)",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default=32,
        help="Numerical precision to use for model (32/16/bf16) (default: 32)",
    )

    # Model architecture
    parser.add_argument(
        "--graph",
        type=str,
        default="multiscale",
        help="Graph to load and use in graph-based model "
        "(default: multiscale)",
    )
    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=64,
        help="Dimensionality of all hidden representations (default: 64)",
    )
    parser.add_argument(
        "--hidden_dim_grid",
        type=int,
        help=(
            "Dimensionality of hidden representations related "
            "to grid nodes (default: None, use same as hidden_dim)."
        ),
    )
    parser.add_argument(
        "--hidden_dim_edge",
        type=int,
        help=(
            "Dimensionality of hidden representations related to edge nodes "
            "(edge encodings and in edge-level MLPs)"
            "(default: None, use same as hidden_dim_grid)"
        ),
    )
    parser.add_argument(
        "--hidden_dim_mesh_nodes",
        type=int,
        help=(
            "Dimensionality of hidden representations related to mesh nodes "
            "(mesh encodings and in mesh-level MLPs)"
            "(default: None, use same as hidden_dim)"
        ),
    )
    parser.add_argument(
        "--latent_dim",
        type=int,
        default=None,
        help="Dimensionality of latent R.V. at each node (if different than"
        " hidden_dim) (default: None (same as hidden_dim))",
    )
    parser.add_argument(
        "--hidden_layers",
        type=int,
        default=1,
        help="Number of hidden layers in all MLPs (default: 1)",
    )
    parser.add_argument(
        "--processor_layers",
        type=int,
        default=3,
        help="Number of GNN layers in processor GNN (for prob. model: in "
        "decoder) (default: 3)",
    )
    parser.add_argument(
        "--encoder_processor_layers",
        type=int,
        default=1,
        help="Number of on-mesh GNN layers in encoder GNN (default: 1)",
    )
    parser.add_argument(
        "--prior_processor_layers",
        type=int,
        default=1,
        help="Number of on-mesh GNN layers in prior GNN (default: 1)",
    )
    parser.add_argument(
        "--mesh_aggr",
        type=str,
        default="sum",
        help="Aggregation to use for m2m processor GNN layers (sum/mean) "
        "(default: sum)",
    )
    parser.add_argument(
        "--decoder_intra_layer",
        type=str,
        default="interaction",
        choices=INTRA_LAYER_TYPES,
        help="Layer type for the same-level (intra-level) GNN layers of the "
        "GraphEFM hierarchical decoder (default: interaction)",
    )
    parser.add_argument(
        "--attention_heads",
        type=int,
        default=None,
        help="Number of attention heads for attention intra-level layers",
    )
    parser.add_argument(
        "--attention_sites",
        type=str,
        nargs="*",
        default=[],
        choices=SITE_CHOICES,
        help="GraphEFM sites that use sparse attention instead of the "
        "original GNN layer, e.g. decoder.g2m prior.up, or all. Needs "
        "--attention_heads (default: none)",
    )
    parser.add_argument(
        "--attention_edge_mode",
        type=str,
        default="key_value",
        choices=EDGE_MODES,
        help="How edge features enter attention at --attention_sites: added "
        "to keys and values, or as a per-head score bias (default: key_value)",
    )
    parser.add_argument(
        "--output_std",
        action="store_true",
        help="If models should additionally output std.-dev. per "
        "output dimensions "
        "(default: False (no))",
    )
    parser.add_argument(
        "--prior_dist",
        type=str,
        default="isotropic",
        help="Structure of Gaussian distribution in prior network output "
        "(isotropic/diagonal) (default: isotropic)",
    )
    parser.add_argument(
        "--learn_prior",
        type=int,
        default=1,
        help="If the prior should be learned as a mapping from previous state "
        "and forcing, otherwise static with mean 0 (default: 1 (yes))",
    )

    # EDM options
    parser.add_argument(
        "--sigma_min",
        type=float,
        default=0.002,
        help="Minimum value for sigma in EDM (default: 0.002)",
    )
    parser.add_argument(
        "--sigma_max",
        type=float,
        default=88,
        help="Maximum value for sigma in EDM (default: 88)",
    )
    parser.add_argument(
        "--sigma_data",
        type=float,
        default=1,
        help="Expected standard deviation of the data in EDM (default: 1.0)",
    )
    parser.add_argument(
        "--rho",
        type=float,
        default=7,
        help="Rho parameter in EDM (default: 7)",
    )
    parser.add_argument(
        "--sampler",
        type=str,
        default="heun",
        help="Sampler to use in EDM (heun/edm/ddpm) (default: heun)",
    )
    parser.add_argument(
        "--sampler_steps",
        type=int,
        default=20,
        help="Number of steps to use in sampler (default: 20)",
    )
    parser.add_argument(
        "--backbone_model",
        type=str,
        default="graph_diff",
        help="Backbone model to use in EDM (graph_diff) (default: graph_diff)",
    )
    parser.add_argument(
        "--pred_residual",
        action="store_true",
        help="If the EDM model should predict residuals instead of the "
        "next state. NOTE: has no effect for graph_det or graph_crps, which "
        "always use the residual parametrization to match graph_fm",
    )
    parser.add_argument(
        "--channel_mult_noise",
        type=int,
        default=2,
        help="Channel multiplier for noise MLP (default: 2)",
    )

    # Graph-CRPS options
    parser.add_argument(
        "--noise_embedding",
        type=str,
        default="linear",
        help="Type of encoder to use (default: 'linear')",
    )
    parser.add_argument(
        "--noise_dim",
        type=int,
        default=32,
        help="Dimension of the noise vector z, 32 in FGN (default: 32)",
    )
    parser.add_argument(
        "--crps_alpha",
        type=float,
        default=0.95,
        help="Alpha parameter for the Almost Fair CRPS (default: 0.95)",
    )
    parser.add_argument(
        "--graph_parallel_gpus",
        type=int,
        default=None,
        help="Train every batch on this many GPUs with the graph split "
        "over them (one graph-parallel instance). The launch then holds "
        "devices * num_nodes / graph_parallel_gpus instances, each with its "
        "own batch. 0: data-parallel, one batch per GPU (default: all GPUs "
        "of the launch when training graph_efm on several GPUs, else 0)",
    )
    parser.add_argument(
        "--graph_parallel_plan",
        type=str,
        default=None,
        help="Directory or file of the owner plan (owners.pt) with "
        "graph_parallel_gpus parts (default: "
        "graphs/<graph>/plans/<parts>-gpus/owners.pt)",
    )
    parser.add_argument(
        "--graph_parallel_mode",
        type=run_defaults.graph_parallel_mode,
        default="sharded",
        help=SUPPRESS,  # one mode is left; recorded commands name it
    )
    parser.add_argument(
        "--deterministic",
        type=str,
        default="off",
        choices=["on", "off"],
        help="on: the trainer enables torch.use_deterministic_algorithms, "
        "so that a repeat with the same seed on the same number of GPUs "
        "gives identical numbers; sums over graph edges and their "
        "gradients then run as a sorted accumulation on the GPU, which "
        "made an update 4 times longer on one A100 at hidden_dim 1024. "
        "off: the faster default algorithms; repeats differ in the last "
        "bits (default: off)",
    )
    parser.add_argument(
        "--matmul_precision",
        type=str,
        default="high",
        choices=["highest", "high", "medium"],
        help="Precision of float32 matrix products on the GPU "
        "(torch.set_float32_matmul_precision). high and medium allow TF32 "
        "on GPUs that have it (A100, not V100): faster, but about 3 "
        "decimal digits per product, and float32 runs on different "
        "numbers of GPUs then agree only to about 1e-4. highest: full "
        "float32 products, also in cuDNN (default: high)",
    )
    parser.add_argument(
        "--garbage_collection",
        type=str,
        default="freeze",
        choices=["freeze", "default", "log", "off"],
        help="Python garbage collector during training. freeze: after the "
        "first update all existing objects are moved out of its reach, so "
        "that later collections, which stop the update, stay short; "
        "default: the interpreter's collector as it is. For diagnosis, log: "
        "as default, with a record of every collection per update in "
        "saved_models/<run>/garbage-collection-rank<r>.json; off: as log, "
        "with the collector switched off while fitting; these two "
        "synchronise the GPU around every update (default: freeze)",
    )
    parser.add_argument(
        "--train_distr_crps",
        action="store_true",
        help="Run training using CRPS-loss distributed across multiple GPUs"
        "(default: False)",
    )
    parser.add_argument(
        "--channel_mult_emb",
        type=int,
        default=2,
        help="Channel multiplier for noise embedding MLP",
    )
    parser.add_argument(
        "--deterministic_noise_value",
        type=float,
        default=0.,
        help="Value for the noise parameter in the deterministisc version."
    )

    # Graph-CRPS sources of stochasticity, see GraphCRPS
    parser.add_argument(
        "--stochasticity",
        type=str,
        nargs="*",
        default=["fgn"],
        choices=["fgn", "mc", "sdl"],
        help="graph_crps sources of ensemble spread, any combination: fgn "
        "(global noise vector in all conditional layer norms), mc (MC "
        "dropout), sdl (noise on every mesh level, stochastic decomposition "
        "layers) (default: fgn)",
    )
    parser.add_argument(
        "--mc_dropout_p",
        type=float,
        default=0.1,
        help="MC dropout rate of --stochasticity mc (default: 0.1)",
    )
    parser.add_argument(
        "--mc_dropout_scope",
        type=str,
        default="processor",
        choices=["processor", "mesh", "all"],
        help="MLPs with MC dropout: processor (the hierarchical processor "
        "GNNs), mesh (also mesh init and read-out GNNs), all (the whole "
        "backbone) (default: processor)",
    )
    parser.add_argument(
        "--sdl_alpha",
        type=float,
        default=0.235,
        help="Fixed amplitude alpha of the SDL noise (default: 0.235)",
    )
    parser.add_argument(
        "--sdl_noise_dim",
        type=int,
        default=32,
        help="Dimension of the latent vector of each SDL (default: 32)",
    )
    parser.add_argument(
        "--sdl_m_init",
        type=float,
        default=1.0,
        help="Initial value of the learned per-channel SDL modulation m "
        "(default: 1.0)",
    )
    parser.add_argument(
        "--sdl_points",
        type=str,
        default="down",
        choices=["down", "init"],
        help="Where the SDL noise is injected: down (on every level in each "
        "processor down sweep), init (once per level after mesh init) "
        "(default: down)",
    )
    parser.add_argument(
        "--sdl_levels",
        type=int,
        nargs="+",
        default=None,
        help="Mesh levels (0 = finest) with SDL noise (default: all)",
    )
    parser.add_argument(
        "--stoch_warmup_epochs",
        type=float,
        default=2,
        help="graph_crps: epochs over which the noise of all sources is "
        "ramped up from 0 (the deterministic model) to full strength, "
        "counted from the start of the crps_finetune schedule (default: 2)",
    )
    parser.add_argument(
        "--crps_epochs",
        type=int,
        default=25,
        help="crps_finetune: epochs of single-step (ar=1) CRPS training, "
        "including the noise ramp (default: 25)",
    )
    parser.add_argument(
        "--crps_ar2_epochs",
        type=int,
        default=5,
        help="crps_finetune: epochs of 2-step rollout CRPS training after "
        "the ar=1 epochs, 0 to skip (default: 5)",
    )
    parser.add_argument(
        "--crps_lr",
        type=float,
        default=1e-4,
        help="crps_finetune: peak learning rate, warmed up from crps_lr/10 "
        "over --warmup_epochs and cosine-annealed back to crps_lr/10 "
        "(default: 1e-4)",
    )
    parser.add_argument(
        "--freeze_backbone_epochs",
        type=int,
        default=0,
        help="crps_finetune: first train only the SDL parameters for this "
        "many epochs (needs --stochasticity sdl) (default: 0)",
    )

    # Training options
    parser.add_argument(
        "--ar_steps_train",
        type=int,
        default=1,
        help="Number of steps to unroll prediction for in loss function "
        "(default: 1)",
    )
    parser.add_argument(
        "--loss",
        type=str,
        default="wmse",
        help="Loss function to use, see metric.py (default: wmse)",
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3, help="learning rate (default: 0.001)"
    )
    parser.add_argument(
        "--min_lr",
        type=float,
        default=1e-3,
        help="Minimum learning rate for cosine annealing (default: 1e-4)",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="adamw",
        choices=["adamw", "muon", "muon_flat", "soap", "soap_muon"],
        help="Optimizer to use. 'muon' applies the Muon optimizer to 2D "
        "hidden weights (AdamW for embeddings/output/1D params); 'muon_flat' "
        "additionally flattens 4D conv weights so Muon optimizes them too; "
        "'soap' runs Adam in the eigenbasis of Shampoo's preconditioner for "
        "all parameters; 'soap_muon' adds Muon-style orthogonalization on "
        "top of SOAP for the same 2D hidden weights 'muon' would take "
        "(default: adamw)",
    )
    parser.add_argument(
        "--optimizer_sharding",
        type=run_defaults.optimizer_sharding,
        default="auto",
        choices=["auto", "none", "zero1"],
        help="zero1: split the AdamW moments over all GPUs of the launch "
        "(ZeRO stage 1, neural_lam/sharded_adamw.py): 8/N instead of 8 "
        "bytes per parameter on each of N GPUs, the same bytes sent as the "
        "gradient all-reduce. Needs --graph_parallel_gpus and --optimizer "
        "adamw; checkpoints keep the format of torch.optim.AdamW. none: "
        "every GPU keeps all moments. auto: zero1 where it applies "
        "(default: auto)",
    )
    parser.add_argument(
        "--muon_momentum",
        type=float,
        default=0.95,
        help="Momentum for the Muon optimizer (default: 0.95)",
    )
    parser.add_argument(
        "--muon_weight_decay",
        type=float,
        default=0.0,
        help="Weight decay for the muon optimizer"
        "(default: 0.0)",
    )
    parser.add_argument(
        "--muon_exclude_patterns",
        nargs="+",
        default=[
            "interior_embedder",
            "boundary_embedder",
            "g2m_embedder",
            "m2g_embedder",
            "output_map",
            "mesh_embedders",
            "mesh_same_embedders",
            "mesh_up_embedders",
            "mesh_down_embedders",
        ],
        help="Parameter-name substrings excluded from the Muon (and "
        "SOAP-Muon) parameter group, i.e. input embeddings and the final "
        "output layer",
    )
    parser.add_argument(
        "--soap_betas",
        type=float,
        nargs=2,
        default=[0.95, 0.95],
        help="Adam betas for the soap optimizer (default: 0.95 0.95)",
    )
    parser.add_argument(
        "--soap_muon_betas",
        type=float,
        nargs=2,
        default=[0.95, 0.98],
        help="Adam betas for the soap_muon optimizer (default: 0.95 0.98)",
    )
    parser.add_argument(
        "--soap_weight_decay",
        type=float,
        default=0.0,
        help="Weight decay for the soap and soap_muon optimizers. Matches "
        "the muon default here; upstream SOAP uses 0.01 (default: 0.0)",
    )
    parser.add_argument(
        "--soap_precondition_frequency",
        type=int,
        default=10,
        help="How often (in steps) soap/soap_muon refresh the preconditioner "
        "eigenbasis. soap_muon tolerates larger values (~40) since the "
        "orthogonalization runs every step (default: 10)",
    )
    parser.add_argument(
        "--soap_muon_disable_sqrt",
        action="store_true",
        help="Disable soap_muon's square-root correction after "
        "orthogonalization (singular-value power 0 instead of 0.5). Changes "
        "the update rule, not the cost: unlike the reference implementation "
        "this one always orthogonalizes with Newton-Schulz, never a full SVD. "
        "Reported to be unstable on some datasets (default: False)",
    )
    parser.add_argument(
        "--val_interval",
        type=int,
        default=1,
        help="Number of epochs training between each validation run "
        "(default: 1)",
    )
    parser.add_argument(
        "--kl_beta",
        type=float,
        default=1.0,
        help="Beta weighting in front of kl-term in ELBO (default: 1)",
    )
    parser.add_argument(
        "--crps_weight",
        type=float,
        default=0,
        help="Weighting for CRPS term of loss, not computed if = 0. CRPS is "
        "computed based on trajectories sampled using prior distribution. "
        "(default: 0)",
    )
    parser.add_argument(
        "--sample_obs_noise",
        type=int,
        default=0,
        help="If observation noise should be sampled during rollouts (both "
        "training and eval), or just mean prediction used "
        "(default: 0 (no))",
    )
    parser.add_argument(
        "--num_sanity_val_steps",
        type=int,
        default=4,
        help="Number of sanity check steps to run before training (default: 4)",
    )
    parser.add_argument(
        "--grad_checkpointing",
        action="store_true",
        help="Older spelling of --ckpt_policy unroll: gradient "
        "checkpointing at each unroll step (default: False)",
    )
    parser.add_argument(
        "--ckpt_policy",
        type=run_defaults.ckpt_policy,
        default="auto",
        choices=checkpointing.CKPT_POLICIES,
        help="Where to use gradient checkpointing (trade compute for "
        "memory). auto: graph_efm on a GPU: the fastest policy that fits "
        "into the GPU's memory, chosen at the first update of every phase "
        "(see neural_lam/auto_checkpoint.py); other models: around each "
        "unroll step when more than one step is unrolled; off: never; "
        "unroll: around every unroll step; internal: around every GNN layer; "
        "unroll+internal: both, nested; latent: like unroll, but each step "
        "is cut into two checkpointed blocks at the latent variable "
        "(encoder | decoder, GraphEFM only); latent+internal: the same with "
        "per-layer checkpoints nested (default: auto)",
    )
    parser.add_argument(
        "--ckpt_unroll_steps",
        type=int,
        default=-1,
        help="With step-level checkpointing, checkpoint only the first K "
        "forecast steps and keep the rest in memory (faster, uses more "
        "memory; see benchmarks/plan_unroll_steps.py to pick K for a memory "
        "budget). -1 = all steps (default: -1)",
    )
    parser.add_argument(
        "--profile_dir",
        type=str,
        default=None,
        help="Profile one training update (peak memory per phase, memory "
        "saved for backward and forward time per region) and write "
        "profile_step.json to this folder; see neural_lam/profiling.py "
        "(default: off)",
    )
    parser.add_argument(
        "--profile_batch",
        type=int,
        default=3,
        help="0-based index of the update to profile (default: 3)",
    )
    parser.add_argument(
        "--no_checkpoints",
        action="store_true",
        help="Do not write any checkpoint file (no saved_models/ folder). "
        "For benchmarks, where every launch would otherwise leave a "
        "checkpoint of weights and optimizer state (about 1.7 GB at width "
        "1024). Training itself is unchanged. Default: checkpoints are "
        "written.",
    )
    parser.add_argument(
        "--profile_snapshot",
        action="store_true",
        help="With --profile_dir: also write a GPU allocator snapshot "
        "(default: False)",
    )
    parser.add_argument(
        "--profile_kernels",
        action="store_true",
        help="With --profile_dir: also write kernels.txt, the operations of "
        "the profiled update sorted by time (default: False)",
    )
    parser.add_argument(
        "--trace_op_memory",
        type=str,
        default=None,
        help="GPU only: record the allocated memory after every operation of "
        "one training update (forward and backward) and write op_memory.json "
        "to this folder; see neural_lam/op_memory.py and "
        "benchmarks/op_memory_plot.py. Slows that update down "
        "(default: off)",
    )
    parser.add_argument(
        "--trace_batch",
        type=int,
        default=3,
        help="0-based index of the update traced by --trace_op_memory "
        "(default: 3)",
    )
    parser.add_argument(
        "--compile_layers",
        action=BooleanOptionalAction,
        default=None,
        help="torch.compile the computation of every GNN layer (fused "
        "kernels; the first update takes 24 to 92 s longer). See "
        "neural_lam/compile_layers.py. --no-compile_layers for tests and "
        "very short runs (default: on when training graph_efm on a GPU)",
    )
    parser.add_argument(
        "--halo_cache",
        action=BooleanOptionalAction,
        default=True,
        help="Graph-parallel training with step-level checkpointing (every "
        "--ckpt_policy except off and internal): keep the halo "
        "rows each checkpointed step block receives in its forward pass and "
        "reuse them when backward recomputes the block, "
        "instead of exchanging them again. Same results; one halo exchange "
        "less per layer and step, at the memory of one step's received "
        "halo rows (2 to 5 %% faster at 0.25 degree, no measurable memory). "
        "No effect otherwise. --no-halo_cache exchanges again "
        "(default: %(default)s)",
    )
    # Older spellings, kept only so that recorded commands still run.
    # Not shown in --help: docs and reports use --ckpt_policy and
    # --deterministic (see resolve_legacy_options).
    parser.add_argument(
        "--checkpoint_granularity",
        choices=tuple(LEGACY_GRANULARITY),
        default=None,
        help=SUPPRESS,
    )
    parser.add_argument(
        "--non_deterministic", action="store_true", help=SUPPRESS
    )
    parser.add_argument(
        "--limit_train_batches",
        type=float,
        default=None,
        help="Limit the training batches per epoch: a fraction (<= 1.0) or a "
        "number of batches (> 1), e.g. for smoke tests (default: all)",
    )
    parser.add_argument(
        "--limit_val_batches",
        type=float,
        default=None,
        help="Limit the validation batches, as --limit_train_batches "
        "(default: all)",
    )
    parser.add_argument(
        "--limit_test_batches",
        type=float,
        default=None,
        help="Limit the test batches (--eval), as --limit_train_batches, "
        "e.g. 1 to only plot an example (default: all)",
    )
    parser.add_argument(
        "--grad_clip",
        type=float,
        default=None,
        help="Clip gradients to this global norm (default: None, no clipping)",
    )
    parser.add_argument(
        "--warmup_epochs",
        type=int,
        default=None,
        help="Linear LR warmup epochs of the flow_map_* and crps_finetune "
        "schedulers (default: 1 for flow_map_pretrain, 5 for "
        "flow_map_finetune, 2 for flow_map_crps, --stoch_warmup_epochs "
        "rounded up for crps_finetune)",
    )
    parser.add_argument(
        "--adaln_zero",
        action="store_true",
        help="GraphDiff backbone: use LN(x) * (1 + scale(emb)) + shift(emb) "
        "with zero-initialised scale/shift in all conditional layer norms, "
        "instead of LN(x) * scale(emb) + shift(emb) (default: False)",
    )

    # Evaluation options
    parser.add_argument(
        "--eval",
        type=str,
        help="Eval model on given data split (val/test) "
        "(default: None (train model))",
    )
    parser.add_argument(
        "--ar_steps_eval",
        type=int,
        default=10,
        help="Number of steps to unroll prediction for during evaluation "
        "(default: 10)",
    )
    parser.add_argument(
        "--input_steps",
        type=int,
        default=2,
        choices=[1, 2],
        help="Number of state steps as input (default: 1)",
    )
    parser.add_argument(
        "--n_example_pred",
        type=int,
        default=None,
        help="Number of example predictions to plot during val/test "
        "(default: 1; 0 if the graph is split over GPUs, where no process "
        "holds a whole field)",
    )
    parser.add_argument(
        "--num_latents_plot",
        type=int,
        default=4,
        help="Number of samples of latent variable to plot (default: 4)",
    )

    # Logger Settings
    parser.add_argument(
        "--logger",
        type=str,
        default="wandb",
        choices=["wandb", "mlflow"],
        help="Logger to use for training (wandb/mlflow) (default: wandb)",
    )
    parser.add_argument(
        "--logger-project",
        type=str,
        default="baltic-sea-forecasting",
        help="Logger project name, for eg. Wandb "
        "(default: baltic-sea-forecasting)",
    )
    parser.add_argument(
        "--val_steps_to_log",
        nargs="+",
        type=int,
        default=[1, 2, 3],
        help="Steps to log val loss for (default: 1 2 3 5 10 15 19)",
    )
    parser.add_argument(
        "--metrics_watch",
        nargs="+",
        default=[],
        help="List of metrics to watch, including any prefix (e.g. val_rmse)",
    )
    parser.add_argument(
        "--var_leads_metrics_watch",
        type=str,
        default="{}",
        help="""JSON string with variable-IDs and lead times to log watched
             metrics (e.g. '{"1": [1, 2], "3": [3, 4]}')""",
    )
    parser.add_argument(
        "--var_leads_val_plot",
        type=str,
        default="{}",
        help="""JSON string with variable-IDs and lead times to plot during
            validation step (e.g. '{"1": [1, 2], "3": [3, 4]}')""",
    )
    parser.add_argument(
        "--current_forcing_step",
        type=int,
        choices=[0, 1],
        default=1,
        help="Include current time t in forcing window (default: 1).",
    )
    parser.add_argument(
        "--num_past_forcing_steps",
        type=int,
        default=2,
        help="Number of past time steps to use as input for forcing data "
        "(default: 2).",
    )
    parser.add_argument(
        "--num_future_forcing_steps",
        type=int,
        default=0,
        help="Number of future time steps to use as input for forcing data",
    )
    parser.add_argument(
        "--current_boundary_step",
        type=int,
        choices=[0, 1],
        default=1,
        help="Include current time t in boundary window (default: 1).",
    )
    parser.add_argument(
        "--num_past_boundary_steps",
        type=int,
        default=2,
        help="Number of past time steps to use as boundary input (default: 2).",
    )
    parser.add_argument(
        "--num_future_boundary_steps",
        type=int,
        default=0,
        help="Number of future time steps to use as atmosphere input "
        "(default: 0)",
    )
    parser.add_argument(
        "--current_atmosphere_step",
        type=int,
        choices=[0, 1],
        default=1,
        help="Include current time t in atmosphere window (default: 1).",
    )
    parser.add_argument(
        "--num_past_atmosphere_steps",
        type=int,
        default=2,
        help="Number of past time steps to use as atmosphere input "
        "(default: 2).",
    )
    parser.add_argument(
        "--num_future_atmosphere_steps",
        type=int,
        default=0,
        help="Number of future time steps to use as boundary input "
        "(default: 0)",
    )
    parser.add_argument(
        "--use_atmosphere_g2m",
        action="store_true",
        help="Use atmosphere as separate grid nodes in g2m encoding "
        "(experimental, default: False).",
    )
    parser.add_argument(
        "--ensemble_size",
        type=int,
        default=5,
        help="Number of ensemble members during evaluation (default: 5)",
    )
    parser.add_argument(
        "--save_ensemble_zarr",
        action="store_true",
        help="Save full ensemble forecasts to zarr during test "
        "(default: False)",
    )
    parser.add_argument(
        "--save_forecasts",
        action="store_true",
        help="Save the full test set (all init_times) ensemble forecasts "
        "and targets to a single zarr store, appended along init_time "
        "one batch at a time (default: False)",
    )
    parser.add_argument(
        "--forecasts_zarr_path",
        type=str,
        default=None,
        help="Path to the zarr store used by --save_forecasts. "
        "If not provided, defaults to "
        "{logger.save_dir}/ensemble_forecasts.zarr",
    )
    parser.add_argument(
        "--scheduler",
        type=str,
        default=None,
        choices=[
            "pretrain",
            "finetune",
            "probabilistic",
            "deterministic",
            "finetune_deterministic",
            "finetune_ar1",
            "crps_finetune",
            *FLOW_MAP_SCHEDULERS,
        ],
        help="Multi-phase training scheduler. flow_map_pretrain (1 deg, "
        "ar=1, flow-map loss), flow_map_finetune (0.25 deg, ar=1, flow-map "
        "loss) and flow_map_crps (ar=--ar_steps_train, CRPS of 1-jump "
        "rollouts, --fmap_objective crps or map+crps) are the three parts "
        "of the FlowMap schedule, each its own run with --load set to the "
        "checkpoint of the previous part. --epochs is the length of the "
        "part. finetune_ar1: the LR schedule of finetune_deterministic "
        "(60 epochs after a 175-epoch pretraining) but all 60 epochs at "
        "ar=1, for models whose AR training is too expensive (FM). "
        "Re-running a part with --load set to its own checkpoint "
        "resumes or extends it (to --epochs in total). crps_finetune: "
        "probabilistic fine-tuning of graph_crps from a (graph_det) "
        "checkpoint given with --load, --crps_epochs at ar=1 (noise ramped "
        "up over --stoch_warmup_epochs) then --crps_ar2_epochs at ar=2, see "
        "training_scripts/graph_crps/README.md.",
    )
    parser.add_argument(
        "--phase_epochs",
        type=int,
        nargs="+",
        default=None,
        help="Epochs of each phase of --scheduler pretrain (3 values, "
        "default 100 200 25) or --scheduler probabilistic (4 values, default "
        "100 200 25 25). The cosine learning-rate curve spans their sum. "
        "With --scheduler probabilistic the last phase uses --crps_weight "
        "if it is above 0, else 1e4. A run that is continued with --load "
        "must be given the same values, and --restore_opt: without it the "
        "optimizer and the learning-rate curve start again at every phase "
        "and at every restart.",
    )
    add_flow_map_args(parser)

    return parser


def check_optimizer_sharding(args):
    """Reject --optimizer_sharding where it would compute something else.

    ``ShardedAdamW`` sums the gradients over all ranks itself. Under ``ddp``
    DistributedDataParallel would already have averaged them, so it is
    allowed with graph-parallel instances only, whose callback hands the
    reduction to it. It splits flat AdamW state, which Muon and SOAP cannot
    use.
    """
    if args.optimizer_sharding == "none":
        return
    if not args.graph_parallel_gpus:
        raise ValueError(
            f"--optimizer_sharding {args.optimizer_sharding} needs "
            "--graph_parallel_gpus: under "
            "ddp the gradients are already averaged by "
            "DistributedDataParallel"
        )
    if args.optimizer != "adamw":
        raise ValueError(
            f"--optimizer_sharding {args.optimizer_sharding} supports "
            "--optimizer adamw only"
        )
    if args.train_distr_crps:
        raise ValueError("--optimizer_sharding does not support --train_distr_crps")


@logger.catch
def main(input_args=None):
    """Main function for training and evaluating models."""
    parser = build_parser()
    args = resolve_legacy_options(parser.parse_args(input_args))
    args.var_leads_metrics_watch = {
        int(k): v for k, v in json.loads(args.var_leads_metrics_watch).items()
    }
    args.var_leads_val_plot = {
        int(k): v for k, v in json.loads(args.var_leads_val_plot).items()
    }

    # Asserts for arguments
    assert (
        args.config_path is not None
    ), "Specify your config with --config_path"
    assert (
        args.ckpt_unroll_steps >= -1
    ), "--ckpt_unroll_steps must be -1 (all) or a number of steps >= 0"
    run_defaults.resolve(args, run_defaults.launch_size(args))
    if args.compile_layers and torch.cuda.is_available():
        run_defaults.check_compiler()  # at once, not after loading data
    assert args.model in MODELS, f"Unknown model: {args.model}"
    assert args.eval in (
        None,
        "val",
        "test",
    ), f"Unknown eval setting: {args.eval}"

    assert args.decoder_intra_layer == "interaction" or args.model == "graph_efm", (
        "--decoder_intra_layer is only implemented for --model graph_efm"
    )
    assert not args.attention_sites or args.model == "graph_efm", (
        "--attention_sites is only implemented for --model graph_efm"
    )
    check_optimizer_sharding(args)

    # Get an (actual) random run id as a unique identifier
    random_run_id = random.randint(0, 9999)

    # Set seed
    seed.seed_everything(args.seed)

    # Load neural-lam configuration and datastore to use
    (
        config,
        datastore,
        datastore_boundary,
        datastore_atmosphere,
        statistics_datastore,
        statistics_datastore_boundary,
        statistics_datastore_atmosphere,
    ) = load_config_and_datastores(config_path=args.config_path)

    graph_dir = datastore.root_path / "graphs" / args.graph
    run_defaults.resolve_plan(args, graph_dir)

    # Create datamodule
    data_module = WeatherDataModule(
        datastore=datastore,
        datastore_boundary=datastore_boundary,
        datastore_atmosphere=datastore_atmosphere,
        statistics_datastore=statistics_datastore,
        statistics_datastore_boundary=statistics_datastore_boundary,
        statistics_datastore_atmosphere=statistics_datastore_atmosphere,
        ar_steps_train=args.ar_steps_train,
        ar_steps_eval=args.ar_steps_eval,
        input_steps=args.input_steps,
        standardize=True,
        num_past_forcing_steps=args.num_past_forcing_steps,
        num_future_forcing_steps=args.num_future_forcing_steps,
        current_forcing_step=bool(args.current_forcing_step),
        current_boundary_step=bool(args.current_boundary_step),
        current_atmosphere_step=bool(args.current_atmosphere_step),
        num_past_boundary_steps=args.num_past_boundary_steps,
        num_future_boundary_steps=args.num_future_boundary_steps,
        num_past_atmosphere_steps=args.num_past_atmosphere_steps,
        num_future_atmosphere_steps=args.num_future_atmosphere_steps,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_atmosphere_g2m=args.use_atmosphere_g2m,
        density_channel=getattr(config.training, "density_channel", None),
        train_distr_crps=args.train_distr_crps,
        seed=args.seed,
        ranks_per_instance=args.graph_parallel_gpus,
    )

    # Instantiate model + trainer
    if torch.cuda.is_available():
        device_name = "cuda"
        # "high" (the default) allows TF32 on the Tensor Cores of A100s
        torch.set_float32_matmul_precision(args.matmul_precision)
        if args.matmul_precision == "highest":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
    else:
        device_name = "cpu"

    # Set devices to use
    if args.devices == ["auto"]:
        devices = "auto"
    else:
        try:
            devices = [int(i) for i in args.devices]
        except ValueError:
            raise ValueError("devices should be 'auto' or a list of integers")

    # Load model parameters Use new args for model
    ModelClass = MODELS[args.model]
    model = ModelClass(
        args,
        config=config,
        datastore=datastore,
        datastore_boundary=datastore_boundary,
        datastore_atmosphere=datastore_atmosphere,
        statistics_datastore=statistics_datastore,
        statistics_datastore_boundary=statistics_datastore_boundary,
        statistics_datastore_atmosphere=statistics_datastore_atmosphere,
    )
    # The GNN layers exist now, so the checkpoint policy can be applied to them
    model.update_checkpointing(args.ar_steps_train)
    if args.compile_layers:
        print(f"torch.compile: {compile_layers(model)} GNN layers compiled")

    if args.eval:
        prefix = f"eval-{args.eval}-"
    else:
        prefix = "train-"
    # graph_crps runs are named by their noise sources, e.g. graph_crps_fgn
    model_name = args.model
    if args.model == "graph_crps" and args.stochasticity:
        model_name += "_" + "_".join(args.stochasticity)
    run_name = (
        f"{prefix}{model_name}-{args.processor_layers}x{args.hidden_dim}-"
        f"{time.strftime('%m_%d_%H')}-{random_run_id:04d}"
    )

    training_logger = utils.setup_training_logger(
        datastore=datastore, args=args, run_name=run_name
    )

    # Callbacks for saving model checkpoint
    callbacks = []
    if args.graph_parallel_gpus:
        if args.graph_parallel_gpus < 0:
            raise ValueError("--graph_parallel_gpus needs a positive count")
        if args.train_distr_crps or args.eval:
            raise ValueError(
                "--graph_parallel_gpus supports training (with validation) "
                "only, and not --train_distr_crps"
            )
        # Imported here: the module needs the distributed runtime only
        # First-party
        from neural_lam.graph_parallel_training import (
            GraphParallelInstances,
            InstanceStrategy,
        )

        callbacks.append(
            GraphParallelInstances(
                plan=args.graph_parallel_plan,
                graph_dir=graph_dir,
                ranks_per_instance=args.graph_parallel_gpus,
                mode=args.graph_parallel_mode,
                seed=args.seed,
            )
        )
    if args.garbage_collection == "freeze":
        # First-party
        from neural_lam.collection_log import freeze_callback

        callbacks.append(freeze_callback())
    elif args.garbage_collection != "default":
        # After GraphParallelInstances: callbacks run in this order, so the
        # runtime's tables exist when the recorder starts (and freezes)
        # First-party
        from neural_lam.collection_log import (
            CollectionRecorder,
            lightning_callback,
        )

        callbacks.append(
            lightning_callback(
                CollectionRecorder(args.garbage_collection),
                f"saved_models/{run_name}",
            )
        )
    if args.ckpt_policy == "auto" and model.supports_latent_split:
        # After GraphParallelInstances (the choice needs the installed
        # model) and before StepMeasurements (it is not part of an update)
        # First-party
        from neural_lam.auto_checkpoint import selection_callback

        callbacks.append(selection_callback())
    callbacks.append(
        pl.callbacks.ModelCheckpoint(
            dirpath=f"saved_models/{run_name}",
            filename="min_val_loss",
            monitor="val_mean_loss",
            mode="min",
        )
    )
    if args.model == "graph_crps":
        # val_mean_loss is the loss of a single ensemble member, which
        # favours low spread. Also keep the best ensemble CRPS.
        callbacks.append(
            pl.callbacks.ModelCheckpoint(
                dirpath=f"saved_models/{run_name}",
                filename="min_val_crps",
                monitor="val_mean_ens_crps",
                mode="min",
            )
        )
    # Separate callback that keeps "last.ckpt" up to date after *every* epoch.
    # A monitored ModelCheckpoint only saves when validation runs, so with
    # --val_interval > 1 (check_val_every_n_epoch != 1, which also makes
    # Lightning save at validation end rather than at train epoch end)
    # last.ckpt would lag up to val_interval epochs behind, and restarting a
    # stage would silently redo that training.
    # ModelCheckpoint(save_top_k=0, save_last=True) does not save at epoch end
    # with pytorch-lightning 2.6.0 (see LastCheckpoint), hence the own class.
    last_ckpt_callback = LastCheckpoint(dirpath=f"saved_models/{run_name}")
    callbacks.append(last_ckpt_callback)
    if args.no_checkpoints:
        callbacks = without_checkpoints(callbacks)
    callbacks.append(StepMeasurements(warmup=5))
    if args.profile_dir:
        callbacks.append(
            StepProfiler(
                args.profile_dir,
                batch_idx=args.profile_batch,
                snapshot=args.profile_snapshot,
                kernels=args.profile_kernels,
            )
        )
    if args.trace_op_memory:
        from .op_memory import OpMemoryTracer  # pylint: disable=C0415

        callbacks.append(
            OpMemoryTracer(args.trace_op_memory, batch_idx=args.trace_batch)
        )
    # Log the LR to the training logger, so that a mis-restored schedule after
    # a restart is visible instead of only showing up as a worse loss.
    callbacks.append(
        pl.callbacks.LearningRateMonitor(logging_interval="epoch")
    )

    # To enable no validation during training, set val_interval to None
    if args.val_interval == 0:
        args.val_interval = None

    def _make_trainer(max_epochs, strategy, extra_callbacks=None):
        """Build a pl.Trainer with the given max_epochs and strategy."""
        cbs = list(callbacks)
        if extra_callbacks:
            cbs.extend(extra_callbacks)
        if args.graph_parallel_gpus:
            # The ddp launch without DistributedDataParallel: gradients are
            # reduced by the GraphParallelInstances callback
            strategy = InstanceStrategy()
        return pl.Trainer(
            max_epochs=max_epochs,
            deterministic=args.deterministic == "on",
            enable_checkpointing=not args.no_checkpoints,
            strategy=strategy,
            accelerator=device_name,
            num_nodes=args.num_nodes,
            devices=devices,
            logger=training_logger,
            log_every_n_steps=1,
            callbacks=cbs,
            check_val_every_n_epoch=args.val_interval,
            precision=args.precision,
            # ShardedAdamW clips the summed gradient itself; Lightning's
            # clipping runs before the optimizer has summed it
            gradient_clip_val=(
                None if args.optimizer_sharding != "none" else args.grad_clip
            ),
            gradient_clip_algorithm="norm",
            limit_train_batches=_limit_batches(args.limit_train_batches),
            limit_val_batches=_limit_batches(args.limit_val_batches),
            limit_test_batches=_limit_batches(args.limit_test_batches),
            num_sanity_val_steps=args.num_sanity_val_steps,
            use_distributed_sampler=not (
                args.train_distr_crps or args.graph_parallel_gpus
            ),
        )

    def _run_phase(
        model,
        data_module,
        max_epochs,
        strategy,
        ckpt_path=None,
        extra_callbacks=None,
    ):
        """Run one training phase, return path to last checkpoint."""
        t = _make_trainer(max_epochs, strategy,
                          extra_callbacks=extra_callbacks)
        if t.global_rank == 0:
            utils.init_training_logger_metrics(
                training_logger, val_steps=args.val_steps_to_log
            )
        # Checkpoints store args (argparse.Namespace) and config objects,
        # which torch>=2.6 refuses to unpickle by default
        t.fit(
            model=model,
            datamodule=data_module,
            ckpt_path=ckpt_path,
            **_CKPT_LOAD_KWARGS,
        )
        return last_ckpt_callback.last_model_path

    def _completed_epochs(ckpt_path):
        """Number of epochs already completed in the given checkpoint."""
        if not ckpt_path:
            return 0
        try:
            ckpt = torch.load(
                ckpt_path, map_location="cpu", mmap=True, weights_only=False
            )
        except (RuntimeError, TypeError, ValueError):
            # mmap requires a zipfile-serialized checkpoint; fall back to a
            # full read (slow, but only done once at startup).
            ckpt = torch.load(
                ckpt_path, map_location="cpu", weights_only=False
            )
        epoch = ckpt.get("epoch")
        if epoch is None:
            print(
                f"[warning] {ckpt_path} has no 'epoch' entry; assuming no "
                "epochs completed, so the schedule starts at phase 1"
            )
            return 0
        return int(epoch) + 1

    def _run_phases(phases):
        """Run a multi-phase schedule, resuming into the middle of it.

        Parameters
        ----------
        phases : list of (label, max_epochs, setup, strategy)
            ``max_epochs`` is cumulative over the whole schedule (as Lightning
            counts epochs). ``setup`` configures model/data for the phase and
            is called for *every* phase, including phases that the checkpoint
            passed with --load has already completed, so that resuming
            mid-schedule reproduces the configuration of the phase that is
            resumed. Phases already completed are not re-run.
        """
        ckpt_path = args.load
        done = _completed_epochs(ckpt_path)
        if done:
            print(
                f"[{args.scheduler}] Resuming from {ckpt_path} with {done} "
                "epoch(s) already completed"
            )
        for label, max_epochs, setup, strategy in phases:
            setup()
            if done >= max_epochs:
                print(f"[{args.scheduler}] {label} -- already done, skipping")
                continue
            print(f"[{args.scheduler}] {label}")
            new_ckpt = _run_phase(
                model, data_module, max_epochs, strategy, ckpt_path=ckpt_path
            )
            # Empty if the phase saved no checkpoint; keep resuming from the
            # checkpoint we came in with rather than restarting from scratch.
            ckpt_path = new_ckpt or ckpt_path
            done = max(done, max_epochs)

    def _set_ar_steps(n_steps):
        """Set the training unroll length for a phase.

        With the default ``--ckpt_policy auto`` the checkpoint policy is
        chosen anew for every phase, since the activations kept for backward
        scale with the unroll length (a 1-step phase that fits in memory can
        run out of it at 2 steps).
        """
        data_module.ar_steps_train = n_steps
        model.ckpt_policy = model.ckpt_policy_requested
        model.ckpt_unroll_steps = args.ckpt_unroll_steps
        model.update_checkpointing(n_steps)

    def _run_crps_finetune():
        """Probabilistic (CRPS) fine-tuning of graph_crps, typically from a
        graph_det checkpoint given with --load.

        Phases, counted from the epoch after the --load checkpoint:
        (0. --freeze_backbone_epochs at ar=1, only the SDL parameters
            trained)
        1. --crps_epochs at ar=1. The noise of all sources is ramped up from 0
           (= the deterministic model) over the first --stoch_warmup_epochs,
           while the LR warms up from crps_lr/10 to crps_lr.
        2. --crps_ar2_epochs at ar=2 (gradient checkpointing on).
        The LR is cosine-annealed from crps_lr to crps_lr/10 over all phases.

        --load from a checkpoint of another scheduler (e.g. graph_det from
        finetune_deterministic) starts the fine-tuning after its last epoch,
        with a fresh optimizer. --load from a crps_finetune checkpoint
        resumes it (optimizer and LR schedule restored), also within the
        noise ramp; a larger --crps_epochs then extends phase 1, as long as
        phase 2 has not started.
        """
        assert args.model == "graph_crps", (
            "--scheduler crps_finetune is for --model graph_crps"
        )
        if args.freeze_backbone_epochs > 0:
            assert "sdl" in model.stochasticity, (
                "--freeze_backbone_epochs needs --stochasticity sdl, it only "
                "trains the SDL parameters"
            )

        start_epoch, same_part = 0, False
        if args.load:
            ckpt = torch.load(
                args.load, map_location="cpu", mmap=True, weights_only=False
            )
            loaded_args = ckpt.get("hyper_parameters", {}).get("args")
            same_part = (
                getattr(loaded_args, "scheduler", None) == "crps_finetune"
            )
            done = _completed_epochs(args.load)
            if same_part:
                start_epoch = ckpt.get("crps_stage_start_epoch", 0)
            else:
                start_epoch = done
            del ckpt
            print(
                f"[crps_finetune] --load {args.load}: "
                + (
                    f"resuming (started at epoch {start_epoch}, "
                    f"{done - start_epoch} epoch(s) done)"
                    if same_part
                    else f"starting CRPS fine-tuning after epoch {done}, "
                    "with a fresh optimizer"
                )
            )
        # Keep the optimizer and LR schedule only within the fine-tuning
        model.restore_opt = same_part
        model.crps_stage_start_epoch = start_epoch

        warmup_epochs = (
            args.warmup_epochs
            if args.warmup_epochs is not None
            else int(np.ceil(args.stoch_warmup_epochs))
        )
        warmup_epochs = max(warmup_epochs, 1)
        total_epochs = (
            args.freeze_backbone_epochs
            + args.crps_epochs
            + args.crps_ar2_epochs
        )
        # Per-epoch LR factor (epochs since the start of the fine-tuning,
        # restored with the scheduler state on resume): linear warmup from
        # 1/10 to 1, then cosine back to 1/10 at the end. A LambdaLR built
        # from the current flags (rather than a SequentialLR, which stores
        # T_max in its state), so that extending the run re-stretches the
        # cosine instead of letting the LR rise again after the old end.
        lr_floor = 0.1

        def _lr_factor(epoch):
            if epoch < warmup_epochs:
                return lr_floor + (1 - lr_floor) * epoch / warmup_epochs
            progress = min(
                (epoch - warmup_epochs)
                / max(total_epochs - warmup_epochs, 1),
                1.0,
            )
            return lr_floor + (1 - lr_floor) * 0.5 * (
                1 + np.cos(np.pi * progress)
            )

        _orig_configure = model.configure_optimizers

        def configure_optimizers_crps(self_ref=model):
            opt = _orig_configure()
            optimizer = opt["optimizer"] if isinstance(opt, dict) else opt
            for param_group in optimizer.param_groups:
                param_group["lr"] = args.crps_lr
                param_group["initial_lr"] = args.crps_lr
            sched = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_factor)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": sched, "interval": "epoch"},
            }

        model.configure_optimizers = configure_optimizers_crps

        def _freeze_phase():
            model.freeze_backbone = True
            _set_ar_steps(1)

        def _ar1_phase():
            model.freeze_backbone = False
            _set_ar_steps(1)

        def _ar2_phase():
            model.freeze_backbone = False
            _set_ar_steps(2)

        phases = []
        end = start_epoch
        if args.freeze_backbone_epochs > 0:
            end += args.freeze_backbone_epochs
            phases.append(
                (
                    f"Phase 0: {args.freeze_backbone_epochs} ep, ar=1, only "
                    "SDL parameters",
                    end,
                    _freeze_phase,
                )
            )
        end += args.crps_epochs
        phases.append(
            (
                f"Phase 1: {args.crps_epochs} ep, ar=1 (noise ramp over "
                f"{args.stoch_warmup_epochs} ep)",
                end,
                _ar1_phase,
            )
        )
        if args.crps_ar2_epochs > 0:
            end += args.crps_ar2_epochs
            phases.append(
                (f"Phase 2: {args.crps_ar2_epochs} ep, ar=2", end, _ar2_phase)
            )
        print(
            f"[crps_finetune] epochs {start_epoch} -> {end}, stochasticity "
            f"{sorted(model.stochasticity)}, lr {args.crps_lr / 10} -> "
            f"{args.crps_lr} -> {args.crps_lr / 10} (warmup {warmup_epochs} "
            f"ep), distributed CRPS: {args.train_distr_crps}"
        )

        ckpt_path = args.load
        done = _completed_epochs(ckpt_path)
        for label, max_epochs, setup in phases:
            setup()
            if done >= max_epochs:
                print(f"[crps_finetune] {label} -- already done, skipping")
                continue
            print(f"[crps_finetune] {label}")
            new_ckpt = _run_phase(
                model, data_module, max_epochs, "ddp", ckpt_path=ckpt_path
            )
            ckpt_path = new_ckpt or ckpt_path
            done = max(done, max_epochs)
            # Later phases continue from this run's checkpoint: keep its
            # optimizer state and LR schedule
            model.restore_opt = True

    def _add_cosine_lr(model, max_epochs):
        """Attach a CosineAnnealingLR scheduler to the model."""
        _orig_configure = model.configure_optimizers

        def configure_optimizers_with_cosine(self_ref=model):
            opt = _orig_configure()
            if isinstance(opt, dict):
                optimizer = opt["optimizer"]
            else:
                optimizer = opt
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max_epochs, eta_min=1e-5
            )
            return {"optimizer": optimizer, "lr_scheduler": sched}

        model.configure_optimizers = configure_optimizers_with_cosine

    def _add_finetune_sequential_lr(
        model,
        warmup_epochs,
        finetune_epochs,
        initial_lr,
        lr,
        eta_min,
    ):
        """Linear LR warmup then cosine decay over finetune_epochs."""
        _orig_configure = model.configure_optimizers

        def configure_optimizers_finetune(self_ref=model):
            opt = _orig_configure()
            if isinstance(opt, dict):
                optimizer = opt["optimizer"]
            else:
                optimizer = opt
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr
            linear_warmup = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=initial_lr / lr,
                end_factor=1.0,
                total_iters=warmup_epochs,
            )
            cosine_annealing = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=finetune_epochs - warmup_epochs,
                eta_min=eta_min,
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[linear_warmup, cosine_annealing],
                milestones=[warmup_epochs],
            )
            return {"optimizer": optimizer, "lr_scheduler": scheduler}

        model.configure_optimizers = configure_optimizers_finetune

    if args.phase_epochs is not None and args.scheduler not in (
        "pretrain",
        "probabilistic",
    ):
        raise ValueError(
            "--phase_epochs is only for --scheduler pretrain and "
            "--scheduler probabilistic"
        )

    if args.eval:
        strategy = (
            "ddp" if args.kl_beta > 0 else "ddp_find_unused_parameters_true"
        )
        trainer = _make_trainer(args.epochs, strategy)
        if trainer.global_rank == 0:
            utils.init_training_logger_metrics(
                training_logger, val_steps=args.val_steps_to_log
            )
        trainer.test(
            model=model,
            datamodule=data_module,
            ckpt_path=args.load,
            **_CKPT_LOAD_KWARGS,
        )

    elif args.scheduler == "pretrain":
        ends = phase_ends(args.phase_epochs, (100, 200, 25))
        lengths = [ends[0], ends[1] - ends[0], ends[2] - ends[1]]
        total_epochs = ends[-1]
        _add_cosine_lr(model, total_epochs)

        def _pretrain_p1():
            model.kl_beta = 0.0
            _set_ar_steps(1)

        def _pretrain_p2():
            model.kl_beta = 0.1

        def _pretrain_p3():
            _set_ar_steps(2)

        _run_phases(
            [
                (
                    f"Phase 1/3: {lengths[0]} epochs, ar=1, kl_beta=0",
                    ends[0],
                    _pretrain_p1,
                    "ddp_find_unused_parameters_true",
                ),
                (
                    f"Phase 2/3: {lengths[1]} epochs, ar=1, kl_beta=0.1",
                    ends[1],
                    _pretrain_p2,
                    "ddp",
                ),
                (
                    f"Phase 3/3: {lengths[2]} epochs, ar=2, kl_beta=0.1",
                    ends[2],
                    _pretrain_p3,
                    "ddp",
                ),
            ]
        )

    elif args.scheduler == "finetune":
        prior_done = 325
        warmup_epochs = 5
        finetune_epochs = 165
        _add_finetune_sequential_lr(
            model,
            warmup_epochs=warmup_epochs,
            finetune_epochs=finetune_epochs,
            initial_lr=1e-5,
            lr=1e-4,
            eta_min=1e-5,
        )

        def _finetune_p1():
            model.kl_beta = 0.0
            model.crps_weight = 0.0
            _set_ar_steps(1)

        def _finetune_p2():
            model.kl_beta = 0.1
            model.crps_weight = 0.0
            _set_ar_steps(1)

        def _finetune_p3():
            model.kl_beta = 0.1
            model.crps_weight = 0.0
            _set_ar_steps(2)

        def _finetune_p4():
            model.kl_beta = 0.1
            model.crps_weight = 1e6
            _set_ar_steps(2)

        _run_phases(
            [
                (
                    "Phase 1/4: 5 ep warmup, ar=1, kl_beta=0, "
                    "strategy=ddp_find_unused_parameters_true",
                    prior_done + warmup_epochs,
                    _finetune_p1,
                    "ddp_find_unused_parameters_true",
                ),
                (
                    "Phase 2/4: 150 ep, ar=1, kl_beta=0.1, strategy=ddp",
                    prior_done + 155,
                    _finetune_p2,
                    "ddp",
                ),
                (
                    "Phase 3/4: 5 ep, ar=2, kl_beta=0.1, strategy=ddp",
                    prior_done + 160,
                    _finetune_p3,
                    "ddp",
                ),
                (
                    "Phase 4/4: 5 ep, ar=2, kl_beta=0.1, crps_weight=1e6, "
                    "strategy=ddp",
                    prior_done + finetune_epochs,
                    _finetune_p4,
                    "ddp",
                ),
            ]
        )

    elif args.scheduler == "probabilistic":
        ends = phase_ends(args.phase_epochs, (100, 200, 25, 25))
        lengths = [ends[0]] + [b - a for a, b in zip(ends, ends[1:])]
        total_epochs = ends[-1]
        # Weight of the CRPS term in the last phase
        last_crps_weight = args.crps_weight if args.crps_weight > 0 else 1e4
        _add_cosine_lr(model, total_epochs)

        def _prob_p1():
            model.crps_weight = 0.0
            model.kl_beta = 0.0
            _set_ar_steps(1)

        def _prob_p2():
            model.kl_beta = 0.1

        def _prob_p3():
            _set_ar_steps(2)

        def _prob_p4():
            model.crps_weight = last_crps_weight

        _run_phases(
            [
                (
                    f"Phase 1/4: {lengths[0]} epochs, kl_beta=0",
                    ends[0],
                    _prob_p1,
                    "ddp_find_unused_parameters_true",
                ),
                (
                    f"Phase 2/4: {lengths[1]} epochs, kl_beta=0.1",
                    ends[1],
                    _prob_p2,
                    "ddp",
                ),
                (
                    f"Phase 3/4: {lengths[2]} epochs, ar=2, kl_beta=0.1",
                    ends[2],
                    _prob_p3,
                    "ddp",
                ),
                (
                    f"Phase 4/4: {lengths[3]} epochs, ar=2, kl_beta=0.1, "
                    f"crps_weight={last_crps_weight:g}",
                    ends[3],
                    _prob_p4,
                    "ddp",
                ),
            ]
        )

    elif args.scheduler == "deterministic":
        total_epochs = 150 + 25
        _add_cosine_lr(model, total_epochs)

        def _det_p1():
            _set_ar_steps(1)

        def _det_p2():
            _set_ar_steps(2)

        _run_phases(
            [
                ("Phase 1/2: 150 epochs, ar=1", 150, _det_p1, "ddp"),
                ("Phase 2/2: 25 epochs, ar=2", 175, _det_p2, "ddp"),
            ]
        )

    elif args.scheduler in ("finetune_deterministic", "finetune_ar1"):
        prior_done = 175
        _add_finetune_sequential_lr(
            model,
            warmup_epochs=5,
            finetune_epochs=60,
            initial_lr=1e-5,
            lr=1e-4,
            eta_min=1e-5,
        )

        def _ft_det_p1():
            _set_ar_steps(1)

        def _ft_det_p2():
            _set_ar_steps(2)

        if args.scheduler == "finetune_ar1":
            # Same length and LR schedule, but no ar=2 phase. Same DDP
            # strategy as the default single-phase training of FM.
            _run_phases(
                [
                    (
                        "Phase 1/1: 60 ep, ar=1",
                        prior_done + 60,
                        _ft_det_p1,
                        "ddp_find_unused_parameters_true",
                    )
                ]
            )
        else:
            _run_phases(
                [
                    (
                        "Phase 1/2: 50 ep, ar=1",
                        prior_done + 50,
                        _ft_det_p1,
                        "ddp",
                    ),
                    (
                        "Phase 2/2: 10 ep, ar=2",
                        prior_done + 60,
                        _ft_det_p2,
                        "ddp",
                    ),
                ]
            )

    elif args.scheduler == "crps_finetune":
        _run_crps_finetune()

    elif args.scheduler in FLOW_MAP_SCHEDULERS:
        assert args.model == "FlowMap", (
            f"--scheduler {args.scheduler} is for --model FlowMap"
        )
        objective, ar_steps, default_warmup = FLOW_MAP_SCHEDULERS[
            args.scheduler
        ]
        if objective is None:
            # The CRPS part: crps or map+crps (map+crps unless given)
            objective = (
                args.fmap_objective
                if args.fmap_objective in ("crps", "map+crps")
                else "map+crps"
            )
        if ar_steps is None:
            ar_steps = args.ar_steps_train if args.ar_steps_train > 1 else 2
        warmup_epochs = (
            default_warmup if args.warmup_epochs is None else args.warmup_epochs
        )

        # Where this part starts. --load is a checkpoint either of the
        # previous part (start a new part after its last epoch) or of this
        # part itself (resume/extend it, keeping the optimizer state).
        start_epoch, same_part = 0, False
        if args.load:
            ckpt = torch.load(
                args.load, map_location="cpu", mmap=True, weights_only=False
            )
            loaded_args = ckpt.get("hyper_parameters", {}).get("args")
            same_part = (
                getattr(loaded_args, "scheduler", None) == args.scheduler
            )
            done = _completed_epochs(args.load)
            if same_part:
                start_epoch = ckpt.get("fmap_stage_start_epoch", 0)
            else:
                start_epoch = done
            del ckpt
            print(
                f"[{args.scheduler}] --load {args.load}: "
                + (
                    f"resuming this part (started at epoch {start_epoch}, "
                    f"{done - start_epoch} epoch(s) done)"
                    if same_part
                    else f"starting a new part after epoch {done}"
                )
            )
            # Keep the optimizer and LR schedule only within a part
            model.restore_opt = same_part
            if same_part and not args.restore_opt:
                print(
                    f"[{args.scheduler}] restoring the optimizer state "
                    "(same part)"
                )
        max_epochs = start_epoch + args.epochs

        model.fmap_objective = objective
        model.fmap_stage_start_epoch = start_epoch
        # A new part restarts the EMA (new resolution or objective)
        model.fmap_reset_ema_on_train_start = not same_part
        _set_ar_steps(ar_steps)

        # Per-epoch LR: linear warmup, then cosine from --lr to --min_lr
        # over the --epochs of this part. The lambda is rebuilt from the
        # current --epochs, so extending a part re-stretches the cosine (the
        # epoch count is restored with the scheduler state).
        part_epochs = args.epochs
        lr_floor = min(args.min_lr / args.lr, 1.0)

        def _lr_factor(epoch):
            warm = min(1.0, (epoch + 1) / warmup_epochs) if warmup_epochs else 1
            progress = min(epoch / max(part_epochs, 1), 1.0)
            cosine = 0.5 * (1 + np.cos(np.pi * progress))
            return warm * (lr_floor + (1 - lr_floor) * cosine)

        _orig_configure = model.configure_optimizers

        def configure_optimizers_flow_map(self_ref=model):
            opt = _orig_configure()
            optimizer = opt["optimizer"] if isinstance(opt, dict) else opt
            for param_group in optimizer.param_groups:
                param_group["lr"] = args.lr
                param_group["initial_lr"] = args.lr
            sched = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_factor)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": sched, "interval": "epoch"},
            }

        model.configure_optimizers = configure_optimizers_flow_map
        if same_part:
            print(
                f"[{args.scheduler}] NOTE: the cosine LR runs over the "
                f"current --epochs {part_epochs}; if this is larger than in "
                "the earlier run of the part, the remaining schedule is "
                "re-stretched"
            )

        # The learned loss weight is unused with the pure CRPS objective
        strategy = (
            "ddp_find_unused_parameters_true"
            if objective == "crps"
            else "ddp"
        )
        print(
            f"[{args.scheduler}] epochs {start_epoch} -> {max_epochs}, "
            f"objective {objective}, ar_steps_train {ar_steps}, "
            f"lr {args.lr} -> {args.min_lr}, warmup {warmup_epochs} epochs"
        )
        _run_phase(
            model, data_module, max_epochs, strategy, ckpt_path=args.load
        )

    else:
        # Default: single-phase training
        strategy = (
            "ddp" if args.kl_beta > 0 else "ddp_find_unused_parameters_true"
        )
        _add_cosine_lr(model, args.epochs)
        trainer = _make_trainer(args.epochs, strategy)
        if trainer.global_rank == 0:
            utils.init_training_logger_metrics(
                training_logger, val_steps=args.val_steps_to_log
            )
        trainer.fit(
            model=model,
            datamodule=data_module,
            ckpt_path=args.load,
            **_CKPT_LOAD_KWARGS,
        )


if __name__ == "__main__":
    main()
