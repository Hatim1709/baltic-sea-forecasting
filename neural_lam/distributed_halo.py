"""Differentiable halo exchange for Njord-style receiver-owned graph partitions.

The function consumes one rank's plan as produced by
``analysis/njord_partitioning/core.py::build_relation_plans``.

Contract
--------
* ``owned_features`` rows are in ``plan['owned_sender_ids']`` order.
* ``plan['sender_global_ids']`` is owned sender IDs followed by halo IDs.
* ``send_local_indices_by_peer`` indexes the owned prefix of that sender order.
* ``recv_local_indices_by_peer`` indexes the full sender order and therefore
  points to halo rows.
* All ranks call this function in the same relation/layer order.

This is a correctness-first, synchronous point-to-point implementation. It
uses ``batch_isend_irecv`` and waits before returning. It is not an overlap or
performance-optimized implementation.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.distributed as dist


def _as_index(values: Any, *, device: torch.device) -> torch.Tensor:
    """Convert NumPy/list metadata to a long index tensor on ``device``."""
    return torch.as_tensor(values, dtype=torch.long, device=device)


def _normalise_peer_map(mapping: Mapping[Any, Any] | None) -> dict[int, Any]:
    if mapping is None:
        return {}
    return {int(peer): ids for peer, ids in mapping.items()}


def _check_runtime(owned_features: torch.Tensor, plan: Mapping[str, Any], group=None) -> tuple[int, int]:
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("torch.distributed must be initialized before halo exchange")

    rank = dist.get_rank(group=group)
    world_size = dist.get_world_size(group=group)
    plan_rank = int(plan["rank"])
    if plan_rank != rank:
        raise ValueError(f"Plan is for rank {plan_rank}, but process rank is {rank}")
    if world_size < 2:
        raise ValueError("Halo exchange requires at least two distributed ranks")
    if owned_features.ndim < 1:
        raise ValueError("owned_features must have a node dimension")
    if not owned_features.is_contiguous():
        owned_features = owned_features.contiguous()
    return rank, world_size


def _exchange_forward(
    owned_features: torch.Tensor,
    plan: Mapping[str, Any],
    *,
    group: dist.ProcessGroup | None,
    tag: int,
) -> torch.Tensor:
    """Build [owned rows, halo rows] feature tensor for this rank."""
    rank, world_size = _check_runtime(owned_features, plan, group)
    sender_global_ids = plan["sender_global_ids"]
    owned_count = len(plan["owned_sender_ids"])
    total_sender_count = len(sender_global_ids)
    if owned_features.shape[0] != owned_count:
        raise ValueError(
            "owned_features row count must equal len(plan['owned_sender_ids']) "
            f"({owned_count}), got {owned_features.shape[0]}"
        )

    send_map = _normalise_peer_map(plan.get("send_local_indices_by_peer", {}))
    recv_map = _normalise_peer_map(plan.get("recv_local_indices_by_peer", {}))
    peers = sorted(set(send_map) | set(recv_map))
    wire_tag = tag if str(dist.get_backend(group)).lower() == "gloo" else 0
    for peer in peers:
        if peer < 0 or peer >= world_size or peer == dist.get_rank():
            raise ValueError(f"Invalid communication peer rank: {peer}")

    output = owned_features.new_empty((total_sender_count, *owned_features.shape[1:]))
    output[:owned_count].copy_(owned_features)

    ops: list[dist.P2POp] = []
    recv_buffers: dict[int, torch.Tensor] = {}
    send_buffers: list[torch.Tensor] = []

    # Post receives and sends in deterministic peer order. The receiver's
    # receive order is exactly the sender's send order, as validated by core.py.
    for peer in peers:
        if peer in recv_map:
            recv_idx = _as_index(recv_map[peer], device=owned_features.device)
            if recv_idx.numel() == 0:
                continue
            if torch.any(recv_idx < owned_count) or torch.any(recv_idx >= total_sender_count):
                raise ValueError(f"Receive indices for peer {peer} must address halo rows")
            recv_buf = owned_features.new_empty((recv_idx.numel(), *owned_features.shape[1:]))
            recv_buffers[peer] = recv_buf
            ops.append(dist.P2POp(dist.irecv, recv_buf, peer, group=group, tag=wire_tag))

        if peer in send_map:
            send_idx = _as_index(send_map[peer], device=owned_features.device)
            if send_idx.numel() == 0:
                continue
            if torch.any(send_idx < 0) or torch.any(send_idx >= owned_count):
                raise ValueError(f"Send indices for peer {peer} must address owned rows")
            send_buf = owned_features.index_select(0, send_idx).contiguous()
            send_buffers.append(send_buf)  # Keep storage alive until all sends finish.
            ops.append(dist.P2POp(dist.isend, send_buf, peer, group=group, tag=wire_tag))

    if ops:
        requests = dist.batch_isend_irecv(ops)
        for request in requests:
            request.wait()

    for peer, recv_buf in recv_buffers.items():
        recv_idx = _as_index(recv_map[peer], device=owned_features.device)
        output.index_copy_(0, recv_idx, recv_buf)

    return output


class _HaloExchange(torch.autograd.Function):
    """Forward halo gather with backward gradient return-to-owner."""

    @staticmethod
    def forward(ctx, owned_features, plan, group, tag):
        ctx.plan = plan
        ctx.group = group
        ctx.tag = int(tag)
        ctx.owned_count = len(plan["owned_sender_ids"])
        ctx.input_shape = tuple(owned_features.shape)
        result = _exchange_forward(owned_features, plan, group=group, tag=ctx.tag)
        return result

    @staticmethod
    def backward(ctx, grad_sender_features):
        if grad_sender_features is None:
            return None, None, None, None

        plan = ctx.plan
        group = ctx.group
        rank = dist.get_rank(group=group)
        world_size = dist.get_world_size(group=group)
        owned_count = ctx.owned_count
        grad_owned = grad_sender_features[:owned_count].contiguous().clone()

        send_map = _normalise_peer_map(plan.get("send_local_indices_by_peer", {}))
        recv_map = _normalise_peer_map(plan.get("recv_local_indices_by_peer", {}))
        peers = sorted(set(send_map) | set(recv_map))
        for peer in peers:
            if peer < 0 or peer >= world_size or peer == rank:
                raise ValueError(f"Invalid communication peer rank in backward: {peer}")

        # Reverse the forward exchange:
        # - send gradients for rows received as halos in forward;
        # - receive gradients for rows sent to the peer in forward.
        ops: list[dist.P2POp] = []
        recv_buffers: dict[int, torch.Tensor] = {}
        send_buffers: list[torch.Tensor] = []
        backward_tag = ctx.tag + 1 if str(dist.get_backend(group)).lower() == "gloo" else 0

        for peer in peers:
            if peer in recv_map:
                halo_idx = _as_index(recv_map[peer], device=grad_sender_features.device)
                grad_buf = grad_sender_features.index_select(0, halo_idx).contiguous()
                send_buffers.append(grad_buf)
                ops.append(dist.P2POp(dist.isend, grad_buf, peer, group=group, tag=backward_tag))

            if peer in send_map:
                owner_idx = _as_index(send_map[peer], device=grad_sender_features.device)
                recv_buf = grad_sender_features.new_empty(
                    (owner_idx.numel(), *grad_sender_features.shape[1:])
                )
                recv_buffers[peer] = recv_buf
                ops.append(dist.P2POp(dist.irecv, recv_buf, peer, group=group, tag=backward_tag))

        if ops:
            requests = dist.batch_isend_irecv(ops)
            for request in requests:
                request.wait()

        # Add contributions from remote consumers to the owner rows.
        for peer, recv_buf in recv_buffers.items():
            owner_idx = _as_index(send_map[peer], device=grad_owned.device)
            grad_owned.index_add_(0, owner_idx, recv_buf)

        return grad_owned, None, None, None


def exchange_sender_features(
    owned_features: torch.Tensor,
    plan: Mapping[str, Any],
    *,
    group: dist.ProcessGroup | None = None,
    tag: int = 100,
) -> torch.Tensor:
    """Return local sender features followed by received halo features.

    Args:
        owned_features: Tensor whose first dimension follows
            ``plan['owned_sender_ids']``. Other dimensions are arbitrary feature
            dimensions, e.g. ``[num_owned_nodes, hidden_width]``.
        plan: One rank's plan from ``build_relation_plans(...)[rank]``.
        group: Process group. The plan's peer IDs must use the rank numbering
            expected by that group. The initial implementation is intended for
            the default process group.
        tag: Base point-to-point tag; backward uses ``tag + 1``.

    Returns:
        Tensor in ``plan['sender_global_ids']`` order: owned rows first, then
        halo rows. The operation is differentiable: halo-row gradients are
        returned to their owners and summed with local gradients.

    All ranks must call this function in the same order for each relation and
    layer. This implementation waits for communication before returning.
    """
    if not isinstance(owned_features, torch.Tensor):
        raise TypeError("owned_features must be a torch.Tensor")
    if not isinstance(tag, int) or tag < 0:
        raise ValueError("tag must be a non-negative integer")
    return _HaloExchange.apply(owned_features, plan, group, tag)
