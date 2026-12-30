"""Graph-parallel execution of the existing Njord graph layers.

The graph is split over N ranks (GPUs). A rank owns a set of grid and mesh
nodes and every edge whose receiver it owns; it stores and computes the rows
it owns and nothing else (*sharded mode*). Static features, the loss mask and
the batch are sliced once, so every tensor of the model has ``owned`` instead
of ``global`` rows. Before a layer runs, the sender rows that other ranks own
are fetched by a differentiable halo exchange, the only communication of
activations.

Each rank computes its part ``L_r`` of the objective, ``sum_r L_r = L``, and
calls ``backward`` on it. Call ``sum_parameter_gradients`` exactly once after
backward, or let ``ShardedAdamW`` sum the gradients. Do not also wrap the
model in DistributedDataParallel, which would reduce twice.
``validation_step`` evaluates the model's validation metrics with one
all-reduce per batch.

Two earlier modes, ``assembled`` and ``owner_valid``, were removed: sharded
mode gave the same results in less time and memory in every measurement. They
remain on the branch ``global-model`` for repeating older runs.
"""

# Standard library
from dataclasses import dataclass
from functools import wraps
from itertools import count
from types import MethodType, SimpleNamespace
from typing import Dict, Optional

# Third-party
import torch
import torch.distributed as dist
from torch import nn

# Local
from .bipartite_attention import BipartiteEdgeAttention
from .interaction_net import FlexibleNet, InteractionNet

_TAGS = count()

# Layer classes that ``ReceiverOwnedLayer`` can execute. PropagationNet and
# the static-edge control are InteractionNets. All of them compute the new
# row of a receiver from that receiver's own incoming edges only; for the
# attention layer this includes its softmax.
GRAPH_LAYERS = (InteractionNet, FlexibleNet, BipartiteEdgeAttention)


def _group_info(group):
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("Initialize torch.distributed before graph sharding")
    rank = dist.get_rank(group)
    return rank, dist.get_world_size(group)


def _integer_ids(value, label):
    if not isinstance(value, torch.Tensor) or value.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError(f"{label} must be an integer tensor")
    return value.detach().to(device="cpu", dtype=torch.long).contiguous()


@dataclass
class ReceiverPartition:
    """CPU index metadata; sender and receiver IDs have separate namespaces."""

    owned_sender_ids: torch.Tensor
    owned_node_ids: torch.Tensor
    halo_node_ids: torch.Tensor
    sender_global_ids: torch.Tensor
    owned_edge_ids: torch.Tensor
    src_local: torch.Tensor
    dst_local: torch.Tensor
    send_local_indices: torch.Tensor
    send_ids: torch.Tensor
    recv_ids: torch.Tensor
    send_ids_by_peer: Dict[int, torch.Tensor]
    recv_ids_by_peer: Dict[int, torch.Tensor]
    send_local_indices_by_peer: Dict[int, torch.Tensor]
    recv_local_indices_by_peer: Dict[int, torch.Tensor]
    receiver_degree: torch.Tensor
    sender_count: int
    receiver_count: int
    edge_count: int


def build_receiver_partition(
    edge_index, sender_owner, receiver_owner, rank, partition_count=2
):
    """Keep all incoming edges of owned receivers, in original edge order."""
    edges = _integer_ids(edge_index, "edge_index")
    send_owner = _integer_ids(sender_owner, "sender_owner")
    recv_owner = _integer_ids(receiver_owner, "receiver_owner")
    if (
        isinstance(partition_count, bool)
        or not isinstance(partition_count, int)
        or partition_count < 1
    ):
        raise ValueError("partition_count must be a positive integer")
    if (
        isinstance(rank, bool)
        or not isinstance(rank, int)
        or not (0 <= rank < partition_count)
    ):
        raise ValueError("Rank must be within the partition count")
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError("edge_index must have shape (2, E)")
    for owners in (send_owner, recv_owner):
        if (
            owners.ndim != 1
            or not ((owners >= 0) & (owners < partition_count)).all()
        ):
            raise ValueError("Ownership labels must be within partition_count")
    for endpoints, owners in zip(edges, (send_owner, recv_owner)):
        if endpoints.numel() and (
            endpoints.min() < 0 or endpoints.max() >= owners.numel()
        ):
            raise ValueError("Edge endpoint outside its node namespace")

    src, dst = edges
    owned_src = torch.where(send_owner == rank)[0]
    owned_dst = torch.where(recv_owner == rank)[0]
    edge_ids = torch.where(recv_owner[dst] == rank)[0]
    local_src, local_dst = src[edge_ids], dst[edge_ids]
    halo = torch.unique(local_src[send_owner[local_src] != rank], sorted=True)
    senders = torch.cat((owned_src, halo))
    src_map = torch.full_like(send_owner, -1)
    src_map[senders] = torch.arange(senders.numel())
    dst_map = torch.full_like(recv_owner, -1)
    dst_map[owned_dst] = torch.arange(owned_dst.numel())
    send_ids = torch.unique(
        src[(send_owner[src] == rank) & (recv_owner[dst] != rank)],
        sorted=True,
    )
    send_by_peer, recv_by_peer = {}, {}
    for peer in range(partition_count):
        if peer == rank:
            continue
        outgoing = torch.unique(
            src[(send_owner[src] == rank) & (recv_owner[dst] == peer)],
            sorted=True,
        )
        incoming = halo[send_owner[halo] == peer]
        if outgoing.numel():
            send_by_peer[peer] = outgoing
        if incoming.numel():
            recv_by_peer[peer] = incoming
    return ReceiverPartition(
        owned_sender_ids=owned_src,
        owned_node_ids=owned_dst,
        halo_node_ids=halo,
        sender_global_ids=senders,
        owned_edge_ids=edge_ids,
        src_local=src_map[local_src],
        dst_local=dst_map[local_dst],
        send_local_indices=src_map[send_ids],
        send_ids=send_ids,
        recv_ids=halo,
        send_ids_by_peer=send_by_peer,
        recv_ids_by_peer=recv_by_peer,
        send_local_indices_by_peer={
            peer: src_map[ids] for peer, ids in send_by_peer.items()
        },
        recv_local_indices_by_peer={
            peer: src_map[ids] for peer, ids in recv_by_peer.items()
        },
        receiver_degree=torch.bincount(dst, minlength=recv_owner.numel())[
            owned_dst
        ],
        sender_count=send_owner.numel(),
        receiver_count=recv_owner.numel(),
        edge_count=edges.shape[1],
    )


def _exchange(sends, receives, peers, group, tag):
    """Post every nonempty peer operation together, including one-way edges."""
    ops = []
    for send, recv, peer in zip(sends, receives, peers):
        if recv.numel():
            ops.append(dist.P2POp(dist.irecv, recv, peer, group, tag))
        if send.numel():
            ops.append(dist.P2POp(dist.isend, send, peer, group, tag))
    if ops:
        for request in dist.batch_isend_irecv(ops):
            request.wait()


class _HaloCache:
    """Halo rows one checkpointed forecast step received in its forward pass.

    A checkpointed step runs its forward pass twice: once in forward, and
    again when backward recomputes it. The weights do not change in between,
    so every halo exchange of the recomputation would receive exactly the
    rows it received the first time. The cache keeps those rows (record) and
    hands them back in the same order (replay), so the recomputation does not
    communicate. Backward still runs every adjoint exchange: a replayed
    ``_HaloExchange`` has the same backward as a communicating one.

    Every rank records and replays the same sequence of its own exchanges,
    and a replay issues no communication, so ranks cannot fall out of step.
    """

    def __init__(self):
        self.state = "record"  # then "replay", then "spent"
        self.halos = []
        self.position = 0

    def store(self, halo):
        self.halos.append(halo)

    def take(self, shape, dtype, device):
        if self.position >= len(self.halos):
            raise RuntimeError(
                "Halo cache: the recomputation runs more halo exchanges than "
                f"the forward pass recorded ({len(self.halos)})"
            )
        halo = self.halos[self.position]
        if halo is None:
            raise RuntimeError(
                f"Halo cache: exchange {self.position} was already replayed"
            )
        if (
            list(halo.shape) != list(shape)
            or halo.dtype != dtype
            or halo.device != device
        ):
            raise RuntimeError(
                f"Halo cache: exchange {self.position} of the recomputation "
                f"expects {tuple(shape)} {dtype} on {device}, the forward pass "
                f"recorded {tuple(halo.shape)} {halo.dtype} on {halo.device}"
            )
        # The caller concatenates a copy; drop the cache's reference so the
        # recomputation does not hold the step's halos at its memory peak.
        self.halos[self.position] = None
        self.position += 1
        return halo


# The cache of the checkpointed step whose forward pass or recomputation is
# running now; None outside such a step and in a step without the cache.
_ACTIVE_HALO_CACHE = None


def record_and_replay_halos(step):
    """Wrap a checkpointed step function so its recomputation reuses halos.

    ``ARModel.unroll_ckpt_func`` applies this wrapper (installed as
    ``model.halo_cache_wrapper`` by ``install_graph_parallel``) to the step
    it hands to ``torch.utils.checkpoint`` when ``model.halo_cache`` is on.
    The first call records the received halo rows, the second (the
    recomputation in backward) replays them and then frees them. A further
    call, e.g. a second backward with ``retain_graph=True``, communicates
    again as without the cache.

    Memory: the received halo rows of one step, from its forward pass until
    its recomputation replays them one by one; at most what the step
    receives, a small part of its activations.
    """
    cache = _HaloCache()

    def run(*args):
        global _ACTIVE_HALO_CACHE
        previous = _ACTIVE_HALO_CACHE
        state = cache.state
        cache.position = 0
        _ACTIVE_HALO_CACHE = cache if state != "spent" else None
        try:
            return step(*args)
        finally:
            _ACTIVE_HALO_CACHE = previous
            if state == "record":
                cache.state = "replay"
            elif state == "replay":
                # Non-reentrant checkpointing may stop the recomputation
                # early; either way it does not run again for this backward.
                cache.state = "spent"
                cache.halos.clear()

    return run


class _HaloExchange(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, owned, send_indices, recv_indices, halo_count, peers, group, tag
    ):
        ctx.save_for_backward(*send_indices, *recv_indices)
        ctx.peer_count = len(peers)
        ctx.owned_count = owned.shape[-2]
        ctx.peers, ctx.group, ctx.tag = peers, group, tag
        shape = list(owned.shape)
        shape[-2] = halo_count
        cache = _ACTIVE_HALO_CACHE
        if cache is not None and cache.state == "replay":
            halo = cache.take(shape, owned.dtype, owned.device)
            return torch.cat((owned, halo), dim=-2)
        sends = [
            owned.index_select(-2, ids).contiguous() for ids in send_indices
        ]
        receives = [
            owned.new_empty((*owned.shape[:-2], ids.numel(), owned.shape[-1]))
            for ids in recv_indices
        ]
        _exchange(sends, receives, peers, group, tag)
        halo = owned.new_empty(shape)
        for ids, received in zip(recv_indices, receives):
            halo.index_copy_(-2, ids, received)
        if cache is not None:
            cache.store(halo)
        return torch.cat((owned, halo), dim=-2)

    @staticmethod
    def backward(ctx, gradient):
        saved = ctx.saved_tensors
        send_indices = saved[: ctx.peer_count]
        recv_indices = saved[ctx.peer_count :]
        owned_gradient = gradient[..., : ctx.owned_count, :].contiguous()
        owned_gradient = owned_gradient.clone()
        halo_gradient = gradient[..., ctx.owned_count :, :]
        sends = [
            halo_gradient.index_select(-2, ids).contiguous()
            for ids in recv_indices
        ]
        receives = [
            gradient.new_empty(
                (*gradient.shape[:-2], ids.numel(), gradient.shape[-1])
            )
            for ids in send_indices
        ]
        _exchange(sends, receives, ctx.peers, ctx.group, ctx.tag + 1)
        for ids, received in zip(send_indices, receives):
            # A sender used on multiple peers gets every contribution once.
            owned_gradient.index_add_(-2, ids, received)
        return owned_gradient, None, None, None, None, None, None, None


MODES = ("sharded",)
REMOVED_MODES = ("assembled", "owner_valid")


def check_mode(mode):
    """Refuse everything but sharded mode, with a hint for the old modes."""
    if mode in REMOVED_MODES:
        raise ValueError(
            f"The graph-parallel mode '{mode}' was removed. Use 'sharded', "
            "the only mode left: it computes the same results in less time "
            "and memory. The branch global-model still has the old modes."
        )
    if mode not in MODES:
        raise ValueError(f"mode must be 'sharded', got {mode!r}")


class ReceiverOwnedLayer(nn.Module):
    """Execute an existing layer on the rows this rank owns.

    ``edge_index`` uses separate zero-based sender and receiver namespaces;
    it must not contain InteractionNet's internal concatenation offset.
    The passed layer becomes ``local_layer`` and retains its MLP parameters.
    Install this adapter after loading ordinary model weights and before
    creating the optimizer. Wrapped checkpoint keys gain ``local_layer``.

    Inputs and outputs hold exactly the owned sender, receiver and edge rows,
    in increasing global order; see ``shard_model_state``. No collective is
    issued: remote sender rows come from their owners by halo exchange.

    ``BipartiteEdgeAttention`` runs unchanged on the owned receivers: the
    softmax of a receiver is taken over its incoming edges, which all live
    on the rank that owns it, and the remote senders arrive through the same
    halo exchange as for the other layers (rows of width ``send_dim``; keys
    and values are projected after the exchange).
    """

    def __init__(
        self,
        layer,
        edge_index,
        sender_owner,
        receiver_owner,
        group=None,
    ):
        super().__init__()
        rank, partition_count = _group_info(group)
        if not isinstance(layer, GRAPH_LAYERS):
            raise TypeError(
                "Expected an InteractionNet, FlexibleNet or "
                "BipartiteEdgeAttention layer"
            )
        attention = isinstance(layer, BipartiteEdgeAttention)
        if any(
            hasattr(getattr(layer, name, None), "chunk_sizes")
            for name in ("edge_mlp", "aggr_mlp")
        ):
            raise NotImplementedError("SplitMLPs require a separate adapter")
        if layer.num_rec is None:
            # Attention layers may leave the receiver count open
            if layer.min_rec > len(receiver_owner) or layer.min_send > len(
                sender_owner
            ):
                raise ValueError("Ownership has fewer rows than the layer uses")
        elif int(layer.num_rec) != len(receiver_owner):
            raise ValueError("Receiver ownership disagrees with layer.num_rec")
        self.plan = build_receiver_partition(
            edge_index, sender_owner, receiver_owner, rank, partition_count
        )
        self.group = group
        peer_ranks = sorted(
            self.plan.send_ids_by_peer.keys()
            | self.plan.recv_ids_by_peer.keys()
        )
        self.peers = tuple(
            peer if group is None else dist.get_global_rank(group, peer)
            for peer in peer_ranks
        )
        self.tag = 2 * next(_TAGS)
        self.local_layer = layer
        self._send_buffers, self._recv_buffers = [], []
        empty = torch.empty(0, dtype=torch.long)
        for peer in peer_ranks:
            send_name, recv_name = f"_send_peer_{peer}", f"_recv_peer_{peer}"
            self.register_buffer(
                send_name,
                self.plan.send_local_indices_by_peer.get(peer, empty),
                persistent=False,
            )
            # The metadata contract indexes owned+halo rows; the exchange
            # indexes its separate halo buffer instead.
            self.register_buffer(
                recv_name,
                self.plan.recv_local_indices_by_peer.get(peer, empty)
                - self.plan.owned_sender_ids.numel(),
                persistent=False,
            )
            self._send_buffers.append(send_name)
            self._recv_buffers.append(recv_name)
        # NCCL's first batched P2P call requires all group ranks. Initialize
        # the communicator collectively before allowing sparse/idle ranks.
        dist.barrier(group=group)
        local_edges = torch.stack((self.plan.src_local, self.plan.dst_local))
        count_rec = self.plan.owned_node_ids.numel()
        if isinstance(layer, InteractionNet):
            local_edges[0] += count_rec
        device = layer.edge_index.device
        if attention:
            layer.replace_edge_index(local_edges.to(device), count_rec)
        else:
            layer.edge_index = local_edges.to(device)
            layer.num_rec = count_rec
        # Keep the index buffers on the layer's device: an adapter installed
        # after ``model.to(device)`` would otherwise copy them from the host
        # in every forward call.
        for name, value in self._buffers.items():
            self._buffers[name] = value.to(device)
        self._dropout_checked = None

    def _reject_dropout(self):
        if any(
            getattr(module, "mc_dropout_p", 0.0) > 0.0
            or (
                isinstance(module, nn.Dropout)
                and module.training
                and module.p > 0.0
            )
            for module in self.local_layer.modules()
        ):
            raise NotImplementedError(
                "Graph-parallel layers require deterministic MLPs; "
                "globally indexed dropout is not implemented"
            )
        self._dropout_checked = self.training

    def forward(self, send_rep, rec_rep, edge_rep, emb=None):
        if self._dropout_checked is not self.training:
            # Once per train/eval switch instead of once per call
            self._reject_dropout()
        for value, rows, label in zip(
            (send_rep, rec_rep, edge_rep),
            (
                self.plan.owned_sender_ids.numel(),
                self.plan.owned_node_ids.numel(),
                self.plan.owned_edge_ids.numel(),
            ),
            ("sender", "receiver", "edge"),
        ):
            if value.shape[-2] != rows:
                raise ValueError(
                    f"Wrong owned {label} count: {value.shape[-2]} instead "
                    f"of {rows}"
                )
        if self.peers:
            senders = _HaloExchange.apply(
                send_rep,
                tuple(
                    getattr(self, name).to(send_rep.device)
                    for name in self._send_buffers
                ),
                tuple(
                    getattr(self, name).to(send_rep.device)
                    for name in self._recv_buffers
                ),
                self.plan.halo_node_ids.numel(),
                self.peers,
                self.group,
                self.tag,
            )
        else:
            # No peer sends to or receives from this rank for this relation
            senders = send_rep
        local = self.local_layer(senders, rec_rep, edge_rep, emb)
        if self.plan.owned_edge_ids.numel():
            # Local edges gather from ``senders``: the halo backward is
            # already part of this rank's graph.
            return local
        # A rank without local edges still has to take part in the halo
        # backward of its peers.
        dependency = senders[..., :0, :].sum()
        if isinstance(local, tuple):
            return tuple(value + dependency for value in local)
        return local + dependency


def sum_parameter_gradients(
    module, group=None, bucket_bytes=64 * 2**20, scale=1.0
):
    """Sum partial derivatives once; no averaging and no additional DDP.

    ``scale`` multiplies the summed gradients (``reduce_instance_gradients``
    uses it for the mean over instances).

    One collective decides which parameters received a gradient on any rank
    (the others keep ``None``, as before). Gradients are then summed in
    flattened buckets of at most ``bucket_bytes`` instead of one collective
    and one host synchronization per parameter tensor. Afterwards each
    ``parameter.grad`` is a view into its bucket (a new tensor object, not
    the one backward created).
    """
    if bucket_bytes <= 0:
        raise ValueError("bucket_bytes must be positive")
    _group_info(group)
    parameters = list(module.parameters())
    if not parameters:
        return
    flags = torch.tensor(
        [int(parameter.grad is not None) for parameter in parameters],
        device=parameters[0].device,
        dtype=torch.int64,
    )
    dist.all_reduce(flags, op=dist.ReduceOp.SUM, group=group)
    buckets, filled = {}, {}
    for parameter, flag in zip(parameters, flags.tolist()):
        if not flag:
            continue
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
        gradient = parameter.grad
        key = (gradient.device, gradient.dtype)
        size = gradient.numel() * gradient.element_size()
        groups = buckets.setdefault(key, [[]])
        if groups[-1] and filled[key] + size > bucket_bytes:
            groups.append([])
            filled[key] = 0
        groups[-1].append(parameter)
        filled[key] = filled.get(key, 0) + size
    for groups in buckets.values():
        for members in groups:
            flat = torch.cat([member.grad.reshape(-1) for member in members])
            dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=group)
            if scale != 1.0:
                flat.mul_(scale)
            # Point each gradient at its slice of the reduced bucket instead
            # of copying it back: one kernel per parameter saved.
            sizes = [member.numel() for member in members]
            for member, piece in zip(members, flat.split(sizes)):
                member.grad = piece.view_as(member)


@dataclass(frozen=True)
class InstanceLayout:
    """Ranks of one launch, split into equal graph-parallel instances.

    An instance is what one GPU was before: it holds one batch and computes
    the whole objective of that batch, with the graph split over its
    ``ranks_per_instance`` ranks. Different instances hold different
    batches, as different GPUs do in data-parallel training.
    """

    ranks_per_instance: int
    instances: int
    instance: int
    local_rank: int
    group: Optional[object]


def create_instances(ranks_per_instance):
    """Split the launch into instances of consecutive ranks.

    Rank ``r`` belongs to instance ``r // ranks_per_instance``. Every rank
    must call this once, at the same point of the program: creating a
    process group is a collective of the whole launch. Pass ``layout.group``
    to ``install_graph_parallel`` and to every reduction within an instance.
    With one instance the group is ``None``, the whole launch.
    """
    rank, size = _group_info(None)
    per = int(ranks_per_instance)
    if per < 1 or size % per:
        raise ValueError(
            f"{size} ranks cannot be split into instances of "
            f"{ranks_per_instance}"
        )
    instances = size // per
    group = None
    if instances > 1:
        groups = [
            dist.new_group(list(range(first, first + per)))
            for first in range(0, size, per)
        ]
        group = groups[rank // per]
    return InstanceLayout(per, instances, rank // per, rank % per, group)


def reduce_instance_gradients(module, layout, bucket_bytes=64 * 2**20):
    """Gradient of the mean objective over the batches of all instances.

    Rank ``r`` of instance ``g`` holds the partial derivative ``d_gr`` of
    the objective of its instance's batch. The gradient of the mean over
    the ``G`` instances is ``(1/G) sum_g sum_r d_gr``: one sum over all
    ranks of the launch, divided by ``G``. With one rank per instance this
    is the gradient average of data-parallel training.
    """
    sum_parameter_gradients(
        module, None, bucket_bytes, scale=1.0 / layout.instances
    )


def mean_over_instances(value, layout):
    """Mean over instances of a quantity held as one part per rank."""
    return sum_over_ranks(value) / layout.instances


def owned_row_mask(owner, group=None):
    """Boolean vector over one node namespace: rows this rank owns."""
    rank, _ = _group_info(group)
    return _integer_ids(owner, "owner") == rank


def gather_owned(value, owner, group=None):
    """Copy with the rows of all ranks (dimension -2) of a sharded tensor.

    One all-reduce of the whole tensor. For verification, metrics and
    outputs only; never needed inside the training step.
    """
    mask = owned_row_mask(owner, group).to(value.device)
    value = value.detach()
    if value.shape[-2] != int(mask.sum()):
        raise ValueError("Owner vector disagrees with the row dimension")
    # Owned rows only, in increasing global order
    shape = list(value.shape)
    shape[-2] = mask.numel()
    result = value.new_zeros(shape)
    result.index_copy_(-2, torch.where(mask)[0], value)
    if result.numel():
        dist.all_reduce(result, op=dist.ReduceOp.SUM, group=group)
    return result


def sum_over_ranks(value, group=None):
    """Sum of a per-rank partial quantity, for example the owned loss."""
    result = value.detach().clone().contiguous()
    dist.all_reduce(result, op=dist.ReduceOp.SUM, group=group)
    return result


def _training_step_of_whole_grid(self, *args, **kwargs):
    # Local
    from . import metrics  # pylint: disable=import-outside-toplevel

    with metrics.grid_mask_total(self.loss_mask_total):
        return type(self).training_step(self, *args, **kwargs)


def _wrap_training_step(model):
    """Make grid means inside ``training_step`` parts of the whole-grid mean.

    The CRPS term is ``mean_batch(sum_vars(sum_rows(m * crps) / sum_rows(m)))``.
    With the mask sum of the whole grid as divisor, the term computed on the
    rows of one rank is that rank's part of it, like the ELBO terms, so
    ``sum_r L_r = L`` holds for the whole objective. The divisor applies
    while ``training_step`` runs: a grid mean must not sit inside a function
    that gradient checkpointing recomputes during backward (none does; the
    checkpointed functions return per-row values).
    """
    model.training_step = MethodType(_training_step_of_whole_grid, model)


def validation_step(model, batch, batch_idx=0, group=None, log=False):
    """Run the model's own ``validation_step`` on the rows of this rank.

    The forecast is rolled out by the unchanged model code; latent samples
    agree with the serial model on owned rows as long as all ranks enter with
    the same RNG state. Every
    quantity the step logs or stores is a mean over the grid, that is
    ``sum_rows(mask * value) / sum_rows(mask)``, followed by operations that
    are linear in it. Here each rank sums over its own rows and divides by
    the mask sum of the whole grid, so the values of the ranks add up to the
    serial value. One all-reduce per call forms that sum.

    Afterwards the entries this call appended to ``model.val_metrics`` hold
    the values of the whole grid on every rank, and the logged values of the
    whole grid are returned as a dict of tensors. Pass the batch with all
    grid rows; it is sliced here.

    With ``log=True`` the values of the whole grid are passed on to the
    model's own ``log_dict`` with the arguments of the original call.

    Not covered: sampled observation noise, and example plots, which need
    fields of the whole grid (``gather_owned``).
    """
    # Local
    from . import metrics  # pylint: disable=import-outside-toplevel

    total = getattr(model, "loss_mask_total", None)
    if total is None:
        raise ValueError("Call install_graph_parallel first")
    if model.training:
        raise ValueError("Switch the model to eval() before validation")
    if getattr(model, "sample_obs_noise", False):
        raise NotImplementedError(
            "Graph-parallel validation does not support sample_obs_noise"
        )
    if getattr(model, "n_example_pred", 0):
        raise NotImplementedError(
            "Example plots need fields of the whole grid; set n_example_pred=0"
        )
    rank, _ = _group_info(group)
    try:
        model.trainer
    except (AttributeError, RuntimeError):
        # validation_step asks its trainer which rank may plot
        model.trainer = SimpleNamespace(
            is_global_zero=rank == 0, sanity_checking=False, current_epoch=0
        )
    batch = shard_batch(model, batch)
    stored = {name: len(values) for name, values in model.val_metrics.items()}
    logged, log_arguments = {}, {}
    had_logger = "log_dict" in model.__dict__
    previous_logger = model.__dict__.get("log_dict")

    def capture(dictionary, **arguments):
        logged.update(dictionary)
        log_arguments.update(arguments)

    model.log_dict = capture
    try:
        with torch.no_grad(), metrics.grid_mask_total(total):
            type(model).validation_step(model, batch, batch_idx)
    finally:
        if had_logger:
            model.log_dict = previous_logger
        else:
            del model.log_dict
    # This rank's parts of all logged and stored values in one buffer
    slots = [("log", name, None) for name in sorted(logged)] + [
        ("metric", name, index)
        for name in sorted(model.val_metrics)
        for index in range(stored[name], len(model.val_metrics[name]))
    ]
    parts = [
        torch.as_tensor(
            logged[name] if kind == "log" else model.val_metrics[name][index],
            device=total.device,
        ).detach()
        for kind, name, index in slots
    ]
    if not parts:
        return {}
    flat = torch.cat([part.reshape(-1).to(torch.float64) for part in parts])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=group)
    result = {}
    offset = 0
    for (kind, name, index), part in zip(slots, parts):
        value = flat[offset : offset + part.numel()]
        value = value.reshape(part.shape).to(part.dtype)
        offset += part.numel()
        if kind == "log":
            result[name] = value
        else:
            model.val_metrics[name][index] = value
    if log and result:
        model.log_dict(result, **log_arguments)
    return result


def validation_summary(model):
    """Mean of the stored validation metrics over all entries; empties them.

    Call after ``validation_step`` has run on every validation batch. Returns
    ``{name: (pred_steps, d_state)}``, identical on every rank and without
    the square root and rescaling ``aggregate_and_plot_metrics`` applies.
    """
    result = {}
    for name, values in model.val_metrics.items():
        if values:
            result[name] = torch.cat(values, dim=0).mean(dim=0)
        values.clear()
    return result


def state_names(model):
    """Names and tensors of the state dict, to be taken before the install.

    ``install_graph_parallel`` wraps each graph layer, which renames its
    weights in the state dict, and it replaces stored buffers
    by the rows of one rank. Pass the result to ``keep_serial_state_format``
    after the install.
    """
    return dict(model.state_dict(keep_vars=True))


def keep_serial_state_format(model, names):
    """Read and write state dicts in the format of the serial model.

    Afterwards ``model.state_dict()`` has the names of the model before the
    install, the current values of all parameters, and for every buffer the
    install replaced its value of the whole graph (a CPU copy taken here).
    ``model.load_state_dict`` accepts that format: it loads parameters and
    unreplaced buffers and leaves the replaced buffers, which are constants
    of the graph and the data, as they are. A saved checkpoint is therefore
    the same file for one rank and for any partition.
    """
    current = {
        id(tensor): name
        for name, tensor in model.state_dict(keep_vars=True).items()
    }
    renamed, constants = {}, {}
    for name, tensor in names.items():
        if id(tensor) in current:
            renamed[name] = current[id(tensor)]
        elif isinstance(tensor, nn.Parameter):
            raise ValueError(f"The install replaced the parameter {name}")
        else:
            constants[name] = tensor.detach().cpu().clone()
    module_class = type(model)

    def state_dict(self, *args, **kwargs):
        installed = module_class.state_dict(self, *args, **kwargs)
        return type(installed)(
            (
                name,
                (
                    installed[renamed[name]]
                    if name in renamed
                    else constants[name]
                ),
            )
            for name in names
        )

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        unexpected = [name for name in state_dict if name not in names]
        missing = [name for name in renamed if name not in state_dict]
        if strict and (unexpected or missing):
            raise RuntimeError(
                "State dict is not in the serial format: missing "
                f"{missing[:5]}, unexpected {unexpected[:5]}"
            )
        for name, value in state_dict.items():
            if name in constants and value.shape != constants[name].shape:
                raise RuntimeError(
                    f"{name} has shape {tuple(value.shape)}, the graph of "
                    f"this run {tuple(constants[name].shape)}"
                )
        translated = {
            renamed[name]: value
            for name, value in state_dict.items()
            if name in renamed
        }
        module_class.load_state_dict(self, translated, strict=False, **kwargs)
        return nn.modules.module._IncompatibleKeys(missing, unexpected)

    model.state_dict = MethodType(state_dict, model)
    model.load_state_dict = MethodType(load_state_dict, model)


def wrap_steps_for_training(model, layout):
    """Let a training loop call the model's steps as it calls a serial model.

    For a model installed with ``group=layout.group``. Afterwards

    * ``model.training_step(batch)`` takes the batch of the whole grid,
      returns this rank's part of the objective and logs every value times
      the number of ranks per instance: the mean over all ranks of the
      launch, which ``sync_dist=True`` forms, is then the mean over the
      instances of the values of the whole grid;
    * ``model.validation_step(batch, batch_idx)`` is ``validation_step`` of
      this module with ``log=True``; the mean over all ranks of the values
      it logs is again the mean over instances.

    Every value the training step logs must be a sum of per-rank parts, as
    the objective and its terms are.
    """
    if getattr(model, "loss_mask_total", None) is None:
        raise ValueError("Call install_graph_parallel first")
    inner_training_step = model.training_step
    module_class = type(model)
    ranks = layout.ranks_per_instance

    @wraps(module_class.training_step)
    def training_step(self, batch, *args, **kwargs):
        batch = shard_batch(self, batch)
        had_logger = "log_dict" in self.__dict__
        previous_logger = self.__dict__.get("log_dict")

        def log_scaled(dictionary, **arguments):
            scaled = {
                name: torch.as_tensor(value).detach() * ranks
                for name, value in dictionary.items()
            }
            module_class.log_dict(self, scaled, **arguments)

        self.log_dict = log_scaled
        try:
            return inner_training_step(batch, *args, **kwargs)
        finally:
            if had_logger:
                self.log_dict = previous_logger
            else:
                del self.log_dict

    @wraps(module_class.validation_step)
    def validation_step_of_instance(self, batch, batch_idx=0):
        return validation_step(self, batch, batch_idx, layout.group, log=True)

    model.training_step = MethodType(training_step, model)
    model.validation_step = MethodType(validation_step_of_instance, model)


def _levels(value):
    if isinstance(value, torch.Tensor):
        return [value]
    return [value[index] for index in range(len(value))]


def install_graph_parallel(
    model, owners: Dict[str, torch.Tensor], group=None, mode="sharded"
):
    """Adapt all existing Interaction/Propagation/Flexible layers in a model,
    and the attention layers of ``--attention_sites``.

    Owner keys are ``grid``, ``mesh_0``, ``mesh_1``, ... . Each relation is
    matched against the model's loaded global connectivity, preventing an
    accidental cross-level namespace match. The initial bridge supports a
    common input/output grid; separate auxiliary grid namespaces are pending.
    Returns operator counts by graph relation for run provenance.

    The model state is sliced to owned rows with ``shard_model_state``; pass
    every batch through ``shard_batch``. Every operation of the model outside
    the adapted layers must act on one node row at a time, which holds for
    the GraphEFM training objective. ``mode`` accepts only ``"sharded"``.
    """
    check_mode(mode)
    _, partition_count = _group_info(group)
    if any(isinstance(m, ReceiverOwnedLayer) for m in model.modules()):
        raise ValueError("Graph-parallel adapters are already installed")
    relations = []
    mesh_edges = _levels(model.m2m_edge_index)
    for level, edge_index in enumerate(mesh_edges):
        key = f"mesh_{level}"
        relations.append((f"m2m_{level}", edge_index, key, key))
    relations.extend(
        [
            ("g2m", model.g2m_edge_index, "grid", "mesh_0"),
            ("m2g", model.m2g_edge_index, "mesh_0", "grid"),
        ]
    )
    for direction in ("up", "down"):
        edge_list = _levels(getattr(model, f"mesh_{direction}_edge_index", []))
        for level, edge_index in enumerate(edge_list):
            source, receiver = level, level + 1
            if direction == "down":
                source, receiver = receiver, source
            relations.append(
                (
                    f"mesh_{direction}_{level}",
                    edge_index,
                    f"mesh_{source}",
                    f"mesh_{receiver}",
                )
            )
    required = {
        key for _, _, source, target in relations for key in (source, target)
    }
    if not required.issubset(owners):
        raise ValueError(f"Missing owner namespaces: {required - set(owners)}")
    # Validate every relation before mutating the model.
    normalized = []
    for name, edges, source, target in relations:
        build_receiver_partition(
            edges, owners[source], owners[target], 0, partition_count
        )
        normalized.append((name, edges.detach().cpu(), source, target))
    # A layer with its own edge list that is left unadapted would index rows
    # this rank does not store.
    for module in model.modules():
        if isinstance(
            module._buffers.get("edge_index"), torch.Tensor
        ) and not isinstance(module, GRAPH_LAYERS):
            raise NotImplementedError(
                "Graph-parallel mode has no adapter for "
                f"{type(module).__name__} (for attention use "
                "--attention_sites, not --decoder_intra_layer attention)"
            )
    counts = {name: 0 for name, _, _, _ in normalized}
    replacements = {}

    def adapt(parent):
        for name, child in list(parent._modules.items()):
            if child is None:
                continue
            if isinstance(child, GRAPH_LAYERS):
                if id(child) in replacements:
                    parent._modules[name] = replacements[id(child)]
                    continue
                raw = child.edge_index.detach().cpu().clone()
                # None: an attention layer built without a receiver count.
                # Its relation is then identified by the edge list alone.
                count_rec = child.num_rec
                if count_rec is not None:
                    count_rec = int(count_rec)
                if isinstance(child, InteractionNet):
                    raw[0] -= count_rec
                matches = [
                    row
                    for row in normalized
                    if (count_rec is None or len(owners[row[3]]) == count_rec)
                    and torch.equal(row[1], raw)
                ]
                if len(matches) != 1:
                    raise ValueError(
                        f"Cannot uniquely match layer {name} to graph relation"
                    )
                relation, edges, source, target = matches[0]
                wrapped = ReceiverOwnedLayer(
                    child,
                    edges,
                    owners[source],
                    owners[target],
                    group,
                )
                replacements[id(child)] = wrapped
                parent._modules[name] = wrapped
                counts[relation] += 1
            else:
                adapt(child)

    adapt(model)
    if not replacements:
        raise ValueError("No supported graph layers found in the model")
    # Used by ARModel.unroll_ckpt_func when model.halo_cache is on.
    model.halo_cache_wrapper = record_and_replay_halos
    shard_model_state(model, owners, normalized, group)
    return counts


def _replace_buffer(holder, name, value):
    """Assign a registered buffer, keeping its registration and device."""
    if name not in holder._buffers:
        raise ValueError(f"{name} is not a registered buffer")
    holder._buffers[name] = value


def shard_model_state(model, owners, relations=None, group=None):
    """Keep only this rank's rows of every per-node and per-edge buffer.

    After this call the model works on tensors with ``owned`` rows: grid
    static features and the loss mask (grid nodes), mesh static features
    (mesh nodes of each level) and static edge features (edges whose
    receiver is owned), all in increasing global order. The two reductions
    of the objective then run over owned rows by construction, so each rank
    computes ``L_r`` with ``sum_r L_r = L`` and calls ``backward`` on it.

    The latent sample must agree with the serial model on owned rows:
    ``latent_noise_rows`` makes GraphEFM draw the noise of all latent nodes
    from the shared RNG state and keep its own rows.

    ``model.graph_parallel_rows`` maps each namespace to the owned global
    row indices. Parameters are untouched; sliced buffers make the model's
    ``state_dict`` rank-specific.
    """
    rank, partition_count = _group_info(group)
    if getattr(model, "_graph_parallel_sharded", False):
        raise ValueError("Model state is already sharded")
    # Atmosphere forcing concatenated to the grid features is row-local and
    # sliced with the batch. Separate boundary or atmosphere node sets would
    # need their own ownership namespace.
    for flag in ("boundary_forced", "use_atmosphere_g2m", "sample_obs_noise"):
        if getattr(model, flag, False):
            raise NotImplementedError(
                f"Sharded graph parallelism does not support {flag}"
            )
    if not getattr(model, "hierarchical_graph", False):
        raise NotImplementedError("Sharding requires the hierarchical graph")
    level_count = len(_levels(model.m2m_edge_index))
    rows = {
        key: torch.where(_integer_ids(owners[key], key) == rank)[0]
        for key in ["grid"] + [f"mesh_{level}" for level in range(level_count)]
    }
    counts = {key: len(owners[key]) for key in rows}

    def edge_rows(edge_index, receiver_key):
        receivers = _integer_ids(edge_index, "edge_index")[1]
        owner = _integer_ids(owners[receiver_key], receiver_key)
        return torch.where(owner[receivers] == rank)[0]

    sliced = set()

    def take(holder, name, ids, total):
        value = holder._buffers.get(name)
        if value is None:
            return
        sliced.add((id(holder), name))
        if value.shape[0] != total:
            raise ValueError(
                f"Buffer {name} has {value.shape[0]} rows instead of {total}"
            )
        _replace_buffer(
            holder, name, value.index_select(0, ids.to(value.device))
        )

    grid_total = counts["grid"]
    if isinstance(model._buffers.get("loss_mask"), torch.Tensor):
        # Mask sum of the whole grid, for grid means (validation_step)
        model.register_buffer(
            "loss_mask_total",
            model.loss_mask.detach().sum(dim=0),
            persistent=False,
        )
    for name in ("grid_static_features", "loss_mask", "interior_mask_bool"):
        take(model, name, rows["grid"], grid_total)
    for level in range(level_count):
        key = f"mesh_{level}"
        take(model.mesh_static_features, f"b{level}", rows[key], counts[key])
        edges = _levels(model.m2m_edge_index)[level]
        take(
            model.m2m_features,
            f"b{level}",
            edge_rows(edges, key),
            edges.shape[1],
        )
    take(
        model,
        "g2m_features",
        edge_rows(model.g2m_edge_index, "mesh_0"),
        model.g2m_edge_index.shape[1],
    )
    take(
        model,
        "m2g_features",
        edge_rows(model.m2g_edge_index, "grid"),
        model.m2g_edge_index.shape[1],
    )
    for direction in ("up", "down"):
        edge_list = _levels(getattr(model, f"mesh_{direction}_edge_index", []))
        for level, edges in enumerate(edge_list):
            receiver = level + 1 if direction == "up" else level
            take(
                getattr(model, f"mesh_{direction}_features"),
                f"b{level}",
                edge_rows(edges, f"mesh_{receiver}"),
                edges.shape[1],
            )
    # Nothing with one row per grid node may be left behind unsliced.
    if partition_count > 1:
        for name, value in model._buffers.items():
            if (
                value is not None
                and (id(model), name) not in sliced
                and value.ndim >= 1
                and value.shape[0] == grid_total
            ):
                raise NotImplementedError(
                    f"Buffer {name} has one row per grid node but no "
                    "sharding rule"
                )
    latent_key = f"mesh_{level_count - 1}"
    reference = model.loss_mask
    model.register_buffer(
        "latent_noise_rows",
        rows[latent_key].to(reference.device),
        persistent=False,
    )
    model.latent_noise_count = counts[latent_key]
    _wrap_training_step(model)
    model.graph_parallel_rows = rows
    model.graph_parallel_counts = counts
    model._graph_parallel_sharded = True


def shard_batch(model, batch):
    """Slice every per-grid-node tensor of a batch to this rank's rows.

    Tensors are recognised by the global grid node count on dimension -2,
    as in ``(B, steps, num_grid_nodes, features)``; other entries pass
    through. Slicing happens on the tensor's current device.
    """
    ids = model.graph_parallel_rows["grid"]
    total = model.graph_parallel_counts["grid"]

    def convert(value):
        if isinstance(value, (tuple, list)):
            return type(value)(convert(item) for item in value)
        if (
            isinstance(value, torch.Tensor)
            and value.ndim >= 2
            and value.shape[-2] == total
        ):
            return value.index_select(-2, ids.to(value.device))
        return value

    return convert(batch)
