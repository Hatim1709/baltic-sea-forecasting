"""N-rank receiver-owned execution of the existing Njord graph layers.

This integration bridge keeps the model's global tensor interface: layer
boundaries and feature embedders remain replicated. Edge/receiver MLP work is
partitioned, with differentiable halo exchange.

Two modes exist. In the assembled mode (default) every layer output is
all-reduced back into global order on every rank, and each rank must execute
the same model and the scalar loss divided by group size. In the owner-valid
mode (``owner_valid=True``) no layer output is communicated: tensors keep
their global shape but are correct only on the rows a rank owns, the
objective is summed over owned rows, and each rank calls ``backward`` on its
own partial loss. The halo exchange is the only activation traffic.

In both modes call ``sum_parameter_gradients`` exactly once after backward.
Do not also wrap this model in DistributedDataParallel, which would reduce
twice.
"""

# Standard library
from dataclasses import dataclass
from itertools import count
from typing import Dict

# Third-party
import torch
import torch.distributed as dist
from torch import nn

# Local
from .interaction_net import FlexibleNet, InteractionNet

_TAGS = count()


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


class _HaloExchange(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, owned, send_indices, recv_indices, halo_count, peers, group, tag
    ):
        ctx.save_for_backward(*send_indices, *recv_indices)
        ctx.peer_count = len(peers)
        ctx.owned_count = owned.shape[-2]
        ctx.peers, ctx.group, ctx.tag = peers, group, tag
        sends = [
            owned.index_select(-2, ids).contiguous() for ids in send_indices
        ]
        receives = [
            owned.new_empty((*owned.shape[:-2], ids.numel(), owned.shape[-1]))
            for ids in recv_indices
        ]
        _exchange(sends, receives, peers, group, tag)
        shape = list(owned.shape)
        shape[-2] = halo_count
        halo = owned.new_empty(shape)
        for ids, received in zip(recv_indices, receives):
            halo.index_copy_(-2, ids, received)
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


class _AssembleGlobal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, local, global_ids, total_count, group):
        ctx.save_for_backward(global_ids)
        ctx.group = group
        shape = list(local.shape)
        shape[-2] = total_count
        result = local.new_zeros(shape)
        result.index_copy_(-2, global_ids, local)
        if result.numel():
            dist.all_reduce(result, op=dist.ReduceOp.SUM, group=group)
        return result

    @staticmethod
    def backward(ctx, gradient):
        (global_ids,) = ctx.saved_tensors
        summed = gradient.contiguous().clone()
        if summed.numel():
            dist.all_reduce(summed, op=dist.ReduceOp.SUM, group=ctx.group)
        return summed.index_select(-2, global_ids), None, None, None


class _ScatterOwned(torch.autograd.Function):
    """Owned rows into a zero tensor of global shape, without communication.

    The result is *owner-valid*: rows owned by this rank hold the layer
    output, every other row is zero. ``dependency`` is a zero-size reduction
    of the halo-extended senders; it keeps the halo exchange in the autograd
    graph of ranks without local edges, without a full-size addition.
    """

    @staticmethod
    def forward(ctx, local, dependency, global_ids, total_count):
        ctx.save_for_backward(global_ids)
        ctx.dependency_dtype = dependency.dtype
        shape = list(local.shape)
        shape[-2] = total_count
        result = local.new_zeros(shape)
        result.index_copy_(-2, global_ids, local)
        return result

    @staticmethod
    def backward(ctx, gradient):
        (global_ids,) = ctx.saved_tensors
        return (
            gradient.index_select(-2, global_ids),
            gradient.new_zeros((), dtype=ctx.dependency_dtype),
            None,
            None,
        )


class ReceiverOwnedLayer(nn.Module):
    """Execute an existing layer locally and preserve its global tensor API.

    ``edge_index`` uses separate zero-based sender and receiver namespaces;
    it must not contain InteractionNet's internal concatenation offset.
    The passed layer becomes ``local_layer`` and retains its MLP parameters.
    Install this adapter after loading ordinary model weights and before
    creating the optimizer. Wrapped checkpoint keys gain ``local_layer``.

    With ``owner_valid=False`` the outputs are assembled on every rank with
    an all-reduce (forward and backward). With ``owner_valid=True`` no
    collective is issued: inputs only need to be correct on the rows this
    rank owns, and outputs are correct on owned rows and zero elsewhere.
    That is sufficient because this adapter reads owned rows only and
    receives every remote sender row from its owner. The caller must then
    restrict each final reduction over nodes to owned rows; see
    ``mask_owned_reductions``.
    """

    def __init__(
        self,
        layer,
        edge_index,
        sender_owner,
        receiver_owner,
        group=None,
        owner_valid=False,
    ):
        super().__init__()
        self.owner_valid = bool(owner_valid)
        rank, partition_count = _group_info(group)
        if not isinstance(layer, (InteractionNet, FlexibleNet)):
            raise TypeError("Expected an InteractionNet or FlexibleNet layer")
        if hasattr(layer.edge_mlp, "chunk_sizes") or hasattr(
            layer.aggr_mlp, "chunk_sizes"
        ):
            raise NotImplementedError("SplitMLPs require a separate adapter")
        if int(layer.num_rec) != len(receiver_owner):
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
        for field in (
            "owned_sender_ids",
            "owned_node_ids",
            "owned_edge_ids",
            "send_local_indices",
        ):
            self.register_buffer(
                "_" + field, getattr(self.plan, field), persistent=False
            )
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
        layer.edge_index = local_edges.to(layer.edge_index.device)
        layer.num_rec = count_rec

    def forward(self, send_rep, rec_rep, edge_rep, emb=None):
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
        if send_rep.shape[-2] != self.plan.sender_count:
            raise ValueError("Wrong global sender count")
        if rec_rep.shape[-2] != self.plan.receiver_count:
            raise ValueError("Wrong global receiver count")
        if edge_rep.shape[-2] != self.plan.edge_count:
            raise ValueError("Wrong global edge count")
        source_ids = self._owned_sender_ids.to(send_rep.device)
        receiver_ids = self._owned_node_ids.to(rec_rep.device)
        edge_ids = self._owned_edge_ids.to(edge_rep.device)
        send_indices = tuple(
            getattr(self, name).to(send_rep.device)
            for name in self._send_buffers
        )
        recv_indices = tuple(
            getattr(self, name).to(send_rep.device)
            for name in self._recv_buffers
        )
        owned_senders = send_rep.index_select(-2, source_ids)
        senders = _HaloExchange.apply(
            owned_senders,
            send_indices,
            recv_indices,
            self.plan.halo_node_ids.numel(),
            self.peers,
            self.group,
            self.tag,
        )
        local = self.local_layer(
            senders,
            rec_rep.index_select(-2, receiver_ids),
            edge_rep.index_select(-2, edge_ids),
            emb,
        )
        # Empty-edge ranks must participate in the halo backward too.
        dependency = senders[..., :0, :].sum()
        if self.owner_valid:
            if isinstance(local, tuple):
                nodes, edges = local
                return (
                    _ScatterOwned.apply(
                        nodes,
                        dependency,
                        receiver_ids,
                        self.plan.receiver_count,
                    ),
                    _ScatterOwned.apply(
                        edges, dependency, edge_ids, self.plan.edge_count
                    ),
                )
            return _ScatterOwned.apply(
                local, dependency, receiver_ids, self.plan.receiver_count
            )
        if isinstance(local, tuple):
            nodes, edges = local
            nodes = _AssembleGlobal.apply(
                nodes + dependency,
                receiver_ids,
                self.plan.receiver_count,
                self.group,
            )
            edges = _AssembleGlobal.apply(
                edges + dependency,
                edge_ids,
                self.plan.edge_count,
                self.group,
            )
            return nodes, edges
        return _AssembleGlobal.apply(
            local + dependency,
            receiver_ids,
            self.plan.receiver_count,
            self.group,
        )


def sum_parameter_gradients(module, group=None, bucket_bytes=64 * 2**20):
    """Sum partial derivatives once; no averaging and no additional DDP.

    One collective decides which parameters received a gradient on any rank
    (the others keep ``None``, as before). Gradients are then summed in
    flattened buckets of at most ``bucket_bytes`` instead of one collective
    and one host synchronization per parameter tensor. ``bucket_bytes=0``
    selects the historical per-tensor reduction.
    """
    _group_info(group)
    parameters = list(module.parameters())
    if not parameters:
        return
    if not bucket_bytes:
        for parameter in parameters:
            flag = torch.tensor(
                int(parameter.grad is not None),
                device=parameter.device,
                dtype=torch.int64,
            )
            dist.all_reduce(flag, op=dist.ReduceOp.SUM, group=group)
            if not flag.item():
                continue
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
            dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM, group=group)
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
        groups[-1].append(gradient)
        filled[key] = filled.get(key, 0) + size
    for groups in buckets.values():
        for gradients in groups:
            flat = torch.cat([gradient.reshape(-1) for gradient in gradients])
            dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=group)
            offset = 0
            for gradient in gradients:
                size = gradient.numel()
                gradient.copy_(flat[offset : offset + size].view_as(gradient))
                offset += size


def owned_row_mask(owner, group=None):
    """Boolean vector over one node namespace: rows this rank owns."""
    rank, _ = _group_info(group)
    return _integer_ids(owner, "owner") == rank


def gather_owned(value, owner, group=None):
    """Globally valid copy of an owner-valid tensor (rows on dimension -2).

    One all-reduce of the whole tensor. For verification, metrics and
    outputs only; never needed inside the training step.
    """
    mask = owned_row_mask(owner, group).to(value.device)
    if mask.numel() != value.shape[-2]:
        raise ValueError("Owner vector disagrees with the row dimension")
    result = (value.detach() * mask.to(value.dtype).unsqueeze(-1)).contiguous()
    if result.numel():
        dist.all_reduce(result, op=dist.ReduceOp.SUM, group=group)
    return result


def sum_over_ranks(value, group=None):
    """Sum of a per-rank partial quantity, for example the owned loss."""
    result = value.detach().clone().contiguous()
    dist.all_reduce(result, op=dist.ReduceOp.SUM, group=group)
    return result


def mask_owned_reductions(model, owners, group=None):
    """Restrict the model's two reductions over nodes to owned rows.

    In owner-valid mode every rank holds correct values only on its own
    rows. The training objective combines rows in exactly two places: the
    likelihood sum over grid nodes, weighted by ``loss_mask``, and the KL sum
    over the latent mesh level. Multiplying both by ownership makes each
    rank compute the partial objective ``L_r`` with ``sum_r L_r = L``.
    Call ``backward`` on ``L_r`` itself, not on ``L_r / world_size``.

    Only the training objective is covered. Metrics that divide by the mask
    sum, CRPS and ensemble paths are not, and are rejected or left to the
    caller to gather with ``gather_owned``.
    """
    if getattr(model, "crps_weight", 0.0):
        raise NotImplementedError(
            "Owner-valid graph parallelism supports the ELBO objective only"
        )
    if getattr(model, "_graph_parallel_owned_masks", False):
        raise ValueError("Owned-row masks are already installed")
    loss_mask = getattr(model, "loss_mask", None)
    if not isinstance(loss_mask, torch.Tensor) or loss_mask.ndim != 2:
        raise ValueError("Model has no (grid nodes, features) loss_mask")
    grid = owned_row_mask(owners["grid"], group)
    if grid.numel() != loss_mask.shape[0]:
        raise ValueError("Grid ownership disagrees with loss_mask")
    latent_key = f"mesh_{len(_levels(model.m2m_edge_index)) - 1}"
    latent = owned_row_mask(owners[latent_key], group)
    model.register_buffer(
        "full_loss_mask", loss_mask.detach().clone(), persistent=False
    )
    model.loss_mask = loss_mask * grid.to(loss_mask).unsqueeze(-1)
    model.register_buffer(
        "kl_node_mask",
        latent.to(device=loss_mask.device, dtype=loss_mask.dtype).unsqueeze(-1),
        persistent=False,
    )
    model._graph_parallel_owned_masks = True


def _levels(value):
    if isinstance(value, torch.Tensor):
        return [value]
    return [value[index] for index in range(len(value))]


def install_graph_parallel(
    model, owners: Dict[str, torch.Tensor], group=None, owner_valid=False
):
    """Adapt all existing Interaction/Propagation/Flexible layers in a model.

    Owner keys are ``grid``, ``mesh_0``, ``mesh_1``, ... . Each relation is
    matched against the model's loaded global connectivity, preventing an
    accidental cross-level namespace match. The initial bridge supports a
    common input/output grid; separate auxiliary grid namespaces are pending.
    Returns operator counts by graph relation for run provenance.

    ``owner_valid=True`` removes the per-layer assembly collectives and
    installs the owned-row masks of ``mask_owned_reductions``. Every
    operation of the model outside the adapted layers must then act on one
    node row at a time, which holds for the GraphEFM training objective.
    """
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
    counts = {name: 0 for name, _, _, _ in normalized}
    replacements = {}

    def adapt(parent):
        for name, child in list(parent._modules.items()):
            if child is None:
                continue
            if isinstance(child, (InteractionNet, FlexibleNet)):
                if id(child) in replacements:
                    parent._modules[name] = replacements[id(child)]
                    continue
                raw = child.edge_index.detach().cpu().clone()
                count_rec = int(child.num_rec)
                if isinstance(child, InteractionNet):
                    raw[0] -= count_rec
                matches = [
                    row
                    for row in normalized
                    if len(owners[row[3]]) == count_rec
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
                    owner_valid=owner_valid,
                )
                replacements[id(child)] = wrapped
                parent._modules[name] = wrapped
                counts[relation] += 1
            else:
                adapt(child)

    adapt(model)
    if not replacements:
        raise ValueError("No supported graph layers found in the model")
    if owner_valid:
        mask_owned_reductions(model, owners, group)
    return counts
