"""Train graph-parallel instances with the ordinary Lightning trainer.

An instance is what one GPU was before: it holds one batch, with the graph
split over ``x`` GPUs. A launch of ``G * x`` GPUs trains on ``G`` batches
per update, as data-parallel training on ``G`` GPUs did.

``train_model`` uses the two classes below when ``--graph_parallel_gpus x``
is given. Epochs, learning-rate schedules, phases, logging, validation and
saved checkpoints stay those of the serial training command:

* ``InstanceStrategy`` launches and places the processes as ``ddp`` does but
  does not wrap the model in ``DistributedDataParallel``, whose gradient
  average over all ranks is not the reduction needed here;
* ``GraphParallelInstances`` installs the runtime when fitting starts, after
  a checkpoint was loaded and the model moved to its GPU, forms the gradient
  of the mean objective over the instances after every backward pass, and
  gives all ranks of an instance the same random numbers.

Saved checkpoints keep the format of the serial model
(``keep_serial_state_format``): a run can change its number of GPUs per
instance, or go back to one GPU, at any saved epoch.

With ``ShardedAdamW`` (``--optimizer_sharding zero1``, the default on several
GPUs) the optimizer sums the gradients itself, with a reduce-scatter over the
whole launch, and ``GraphParallelInstances`` only sets its scale ``1/G``. Its
checkpoints have the format of ``torch.optim.AdamW``, so they too load with
any number of GPUs.
"""

# Third-party
import pytorch_lightning as pl
import torch
import torch.distributed as dist
from pytorch_lightning.strategies import DDPStrategy

# Local
from .graph_parallel import (
    create_instances,
    install_graph_parallel,
    keep_serial_state_format,
    reduce_instance_gradients,
    state_names,
    wrap_steps_for_training,
)
from .partition_owners import load_owners
from .sharded_adamw import ShardedAdamW


class InstanceStrategy(DDPStrategy):
    """``ddp`` without ``DistributedDataParallel``."""

    def configure_ddp(self):
        """Gradients are reduced by ``GraphParallelInstances``."""


class GraphParallelInstances(pl.Callback):
    """Install the runtime, reduce gradients, keep instance ranks in step."""

    def __init__(self, plan, graph_dir, ranks_per_instance, mode, seed):
        self.plan = plan
        self.graph_dir = graph_dir
        self.ranks_per_instance = int(ranks_per_instance)
        self.mode = mode
        self.seed = int(seed)
        self.layout = None
        self.sharded_optimizer = False

    def _configure_optimizers(self, trainer):
        """Let a ``ShardedAdamW`` form the gradient instead of this callback.

        Its reduce-scatter runs over the whole launch, as
        ``reduce_instance_gradients`` does, with the same scale ``1/G``.
        Lightning's clipping would run before the optimizer has summed the
        gradients, so the optimizer clips (``max_grad_norm``) instead.
        """
        sharded = [
            optimizer
            for optimizer in trainer.optimizers
            if isinstance(optimizer, ShardedAdamW)
        ]
        if sharded and len(sharded) != len(trainer.optimizers):
            raise ValueError("ShardedAdamW cannot be mixed with optimizers")
        if sharded and trainer.gradient_clip_val:
            raise ValueError(
                "With ShardedAdamW clip in the optimizer (max_grad_norm), "
                "not with the trainer's gradient_clip_val"
            )
        for optimizer in sharded:
            optimizer.group = None
            optimizer.gradient_scale = 1.0 / self.layout.instances
        self.sharded_optimizer = bool(sharded)

    def on_fit_start(self, trainer, pl_module):
        if not isinstance(trainer.strategy, InstanceStrategy):
            raise ValueError("Graph-parallel instances need InstanceStrategy")
        if trainer.accumulate_grad_batches != 1:
            raise ValueError(
                "Graph-parallel instances reduce gradients after every "
                "backward pass; accumulate_grad_batches must be 1"
            )
        if getattr(pl_module, "n_example_pred", 0):
            raise ValueError(
                "Example plots need fields of the whole grid; use "
                "--n_example_pred 0"
            )
        if not (dist.is_available() and dist.is_initialized()):
            raise RuntimeError(
                "Graph-parallel instances need torch.distributed; launch "
                "on GPUs with the ddp launcher"
            )
        installed = getattr(pl_module, "_graph_parallel_layout", None)
        if installed is not None:
            # A later phase of the same run: the model is installed already,
            # but the trainer and its optimizer are new.
            self.layout = installed
            self._configure_optimizers(trainer)
            return
        layout = create_instances(self.ranks_per_instance)
        owners = load_owners(
            self.plan,
            self.graph_dir,
            expected_partitions=self.ranks_per_instance,
        )
        if pl_module.num_total_grid_nodes != pl_module.num_grid_nodes:
            raise ValueError(
                "The owner schema requires identical input/output grid "
                "namespaces"
            )
        if len(owners["grid"]) != pl_module.num_grid_nodes:
            raise ValueError("Grid owners do not match model data rows")
        if any(
            getattr(module, "mc_dropout_p", 0.0) > 0.0
            or (isinstance(module, torch.nn.Dropout) and module.p > 0.0)
            for module in pl_module.modules()
        ):
            raise ValueError(
                "Dropout is not supported: the ranks of an instance must "
                "draw the same random numbers"
            )
        names = state_names(pl_module)
        install_graph_parallel(
            pl_module, owners, group=layout.group, mode=self.mode
        )
        keep_serial_state_format(pl_module, names)
        wrap_steps_for_training(pl_module, layout)
        pl_module._graph_parallel_layout = layout
        self.layout = layout
        self._configure_optimizers(trainer)
        if trainer.is_global_zero:
            print(
                f"[graph-parallel] {layout.instances} instance(s) of "
                f"{layout.ranks_per_instance} GPU(s), mode {self.mode}, "
                f"plan {self.plan}"
                + (
                    ", AdamW state split over the launch (ZeRO-1)"
                    if self.sharded_optimizer
                    else ""
                )
            )

    def _seed(self, trainer, stream):
        """The same seed on the ranks of an instance, another per instance.

        Latent noise is drawn for all nodes on every rank and each rank
        keeps its rows, so the ranks of an instance must hold the same
        generator state. Reseeding at every epoch start also removes any
        difference a rank-dependent code path (logging, plotting, saving on
        rank zero) could have introduced.
        """
        torch.manual_seed(
            self.seed
            + self.layout.instance
            + 7919 * (2 * trainer.current_epoch + stream + 1)
        )

    def on_train_epoch_start(self, trainer, pl_module):
        sampler = getattr(trainer.train_dataloader, "sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(trainer.current_epoch)
        self._seed(trainer, 0)

    def on_validation_epoch_start(self, trainer, pl_module):
        self._seed(trainer, 1)

    def on_validation_epoch_end(self, trainer, pl_module):
        # Training continues after a validation run within an epoch.
        self._seed(trainer, 0)

    def on_after_backward(self, trainer, pl_module):
        if self.sharded_optimizer:
            return  # ShardedAdamW.step sums the gradients
        reduce_instance_gradients(pl_module, self.layout)
