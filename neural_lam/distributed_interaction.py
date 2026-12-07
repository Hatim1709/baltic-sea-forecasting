"""Njord InteractionNet adapter for receiver-owned graph partitions.

The adapter intentionally leaves the existing Njord InteractionNet unchanged.
Each rank builds the same architecture with its local edge_index, exchanges
sender halos, and executes the ordinary Njord layer on local receivers/edges.

Expected plan: one dict from analysis/njord_partitioning/core.py's
build_relation_plans(...)[rank].
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch
import torch.distributed as dist

from .distributed_halo import exchange_sender_features


def make_local_interaction_net(
    plan: Mapping[str, Any],
    input_dim: int,
    *,
    update_edges: bool = True,
    hidden_layers: int = 1,
    hidden_dim: int | None = None,
    edge_chunk_sizes=None,
    aggr_chunk_sizes=None,
    aggr: str = "sum",
    cond_dim: int | None = None,
):
    """Create a Njord InteractionNet whose indices address this rank's plan.

    Requires the Njord source tree and torch-geometric to be importable.
    The returned module has the same parameter shapes as a full-graph layer.
    """
    try:
        from neural_lam.interaction_net import InteractionNet
    except ImportError as exc:
        raise ImportError(
            "Could not import neural_lam.interaction_net. Install Njord's "
            "dependencies and add the Njord repository to PYTHONPATH."
        ) from exc

    n_rec = len(plan["owned_node_ids"])
    src = torch.as_tensor(np.asarray(plan["src_local"]), dtype=torch.long)
    dst = torch.as_tensor(np.asarray(plan["dst_local"]), dtype=torch.long)
    edge_index = torch.stack((src, dst), dim=0)
    return InteractionNet(
        edge_index=edge_index,
        input_dim=input_dim,
        update_edges=update_edges,
        hidden_layers=hidden_layers,
        hidden_dim=hidden_dim,
        edge_chunk_sizes=edge_chunk_sizes,
        aggr_chunk_sizes=aggr_chunk_sizes,
        num_rec=n_rec,
        aggr=aggr,
        cond_dim=cond_dim,
    )


class DistributedInteractionLayer(torch.nn.Module):
    """Run one receiver-owned Njord InteractionNet layer on a distributed graph.

    Tensor ordering contract:
      * owned_sender_features follows plan['owned_sender_ids']
      * owned_receiver_features follows plan['owned_node_ids']
      * owned_edge_features follows plan['owned_edge_ids']

    Output receiver/edge tensors preserve the latter two local orderings.
    """

    def __init__(
        self,
        local_interaction_net: torch.nn.Module,
        plan: Mapping[str, Any],
        *,
        process_group=None,
        communication_tag: int = 100,
    ):
        super().__init__()
        self.local_interaction_net = local_interaction_net
        self.plan = plan
        self.process_group = process_group
        self.communication_tag = int(communication_tag)

    def forward(
        self,
        owned_sender_features: torch.Tensor,
        owned_receiver_features: torch.Tensor,
        owned_edge_features: torch.Tensor,
        emb: torch.Tensor | None = None,
    ):
        sender_with_halo = exchange_sender_features(
            owned_sender_features.movedim(-2, 0),
            self.plan,
            group=self.process_group,
            tag=self.communication_tag,
        )
        return self.local_interaction_net(
            send_rep=sender_with_halo.movedim(0, -2),
            rec_rep=owned_receiver_features,
            edge_rep=owned_edge_features,
            emb=emb,
        )


def all_reduce_parameter_gradients(
    module: torch.nn.Module,
    *,
    process_group=None,
    average: bool = False,
) -> None:
    """Sum replicated parameter gradients across graph ranks.

    Call exactly once after backward and before optimizer.step(). Every rank
    must call this for the same module and in the same parameter order.

    By default gradients are SUMMED. This matches a global objective formed
    from the sum of rank-local losses. Set average=True only if the intended
    objective is the arithmetic mean of rank-local losses.

    This is not a replacement for DDP when combining graph parallelism with
    data parallelism; process-group ownership and loss scaling must be decided
    explicitly by the training integration.
    """
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("torch.distributed must be initialized")
    world_size = dist.get_world_size(group=process_group)
    if world_size < 2:
        return
    for parameter in module.parameters():
        if not parameter.requires_grad:
            continue
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
        dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM, group=process_group)
        if average:
            parameter.grad.div_(world_size)
