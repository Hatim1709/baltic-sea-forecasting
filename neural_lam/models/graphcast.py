# Standard library
from typing import Union

# Third-party
import torch
import torch.distributed as dist
import torch_geometric as pyg

from ..distributed_interaction import (
    DistributedInteractionLayer, make_local_interaction_net,
)

# Local
from .. import utils
from ..config import NeuralLAMConfig
from ..datastore import BaseDatastore
from ..interaction_net import InteractionNet
from .base_graph_model import BaseGraphModel


class GraphCast(BaseGraphModel):
    """
    Full graph-based model that can be used with different
    (non-hierarchical) graphs. Mainly based on GraphCast, but the model from
    Keisler (2022) is almost identical.
    """

    def __init__(
        self,
        args,
        config: NeuralLAMConfig,
        datastore: BaseDatastore,
        datastore_boundary: Union[BaseDatastore, None] = None,
        datastore_atmosphere: Union[BaseDatastore, None] = None,
        **kwargs,
    ):
        super().__init__(
            args,
            config=config,
            datastore=datastore,
            datastore_boundary=datastore_boundary,
            datastore_atmosphere=datastore_atmosphere,
            **kwargs,
        )

        assert (
            not self.hierarchical
        ), "GraphCast does not use a hierarchical mesh graph"

        # grid_dim from data + static + batch_static
        mesh_dim = self.mesh_static_features.shape[1]
        m2m_edges, m2m_dim = self.m2m_features.shape
        utils.rank_zero_print(
            f"Edges in subgraphs: m2m={m2m_edges}, g2m={self.g2m_edges}, "
            f"m2g={self.m2g_edges}"
        )

        # Define sub-models
        # Feature embedders for mesh
        mesh_embedder_blueprint = [self.hidden_dim_mesh_nodes] * (
            args.hidden_layers + 1
        )
        self.mesh_embedder = utils.make_mlp(
            [mesh_dim] + mesh_embedder_blueprint
        )
        self.m2m_embedder = utils.make_mlp([m2m_dim] + self.mlp_blueprint_end)

        # GNNs
        # processor
        self._partition_hidden_dim = args.hidden_dim
        self._partition_hidden_layers = args.hidden_layers
        self._partition_layer_count = args.processor_layers
        processor_nets = [
            InteractionNet(
                self.m2m_edge_index,
                args.hidden_dim,
                hidden_layers=args.hidden_layers,
                aggr=args.mesh_aggr,
            )
            for _ in range(args.processor_layers)
        ]
        self.processor = pyg.nn.Sequential(
            "mesh_rep, edge_rep",
            [
                (net, "mesh_rep, mesh_rep, edge_rep -> mesh_rep, edge_rep")
                for net in processor_nets
            ],
        )

    def enable_partitioned_processor(self, plan):
        """Call after loading weights, before moving model to GPU/optimizer creation.

        Only M2M is partitioned. The full-model bridge is inference-only.
        """
        if not dist.is_initialized() or plan["rank"] != dist.get_rank():
            raise ValueError("Initialize default process group and use its rank plan")
        if hasattr(self, "partitioned_processor"):
            raise RuntimeError("Processor already partitioned")
        owned = torch.as_tensor(plan["owned_node_ids"], dtype=torch.long)
        edges = torch.as_tensor(plan["owned_edge_ids"], dtype=torch.long)
        if not torch.equal(owned, torch.as_tensor(plan["owned_sender_ids"])):
            raise ValueError("M2M sender and receiver ownership must match")
        if owned.numel() == 0 or edges.numel() == 0:
            raise ValueError("Prototype requires nonempty node and edge partitions")
        expected = torch.stack((
            torch.as_tensor(plan["sender_global_ids"])[torch.as_tensor(plan["src_local"])],
            owned[torch.as_tensor(plan["dst_local"])],
        ))
        if not torch.equal(expected, self.m2m_edge_index.cpu()[:, edges]):
            raise ValueError("Partition does not match Njord M2M edge ordering")
        self.register_buffer("partition_nodes", owned, persistent=False)
        self.register_buffer("partition_edges", edges, persistent=False)
        layers = []
        for original in self.processor.children():
            if not isinstance(original, InteractionNet):
                continue
            first = next(original.parameters())
            if first.device.type != "cpu":
                raise ValueError("Enable partitioning before moving model to GPU")
            local = make_local_interaction_net(
                plan, self._partition_hidden_dim,
                hidden_layers=self._partition_hidden_layers,
                aggr=original.aggr,
            )
            local.load_state_dict(original.state_dict())
            layers.append(DistributedInteractionLayer(local, plan))
        if len(layers) != self._partition_layer_count:
            raise RuntimeError("Unexpected PyG Sequential layout")
        self.partitioned_processor = torch.nn.ModuleList(layers)
        del self.processor

    def process_local_mesh(self, mesh_rep):
        """Local nodes in plan order; differentiable M2M computation."""
        edge_rep = self.m2m_embedder(
            self.m2m_features.index_select(0, self.partition_edges)
        )
        edge_rep = self.expand_to_batch(edge_rep, mesh_rep.shape[0])
        for layer in self.partitioned_processor:
            mesh_rep, edge_rep = layer(mesh_rep, mesh_rep, edge_rep)
        return mesh_rep

    def get_num_mesh(self):
        """
        Compute number of mesh nodes from loaded features,
        and number of mesh nodes that should be ignored in encoding/decoding
        """
        return self.mesh_static_features.shape[0], 0

    @property
    def num_grid_connected_mesh_nodes(self):
        """
        Get the total number of mesh nodes that have a connection to
        the grid (e.g. bottom level in a hierarchy)
        """
        return self.mesh_static_features.shape[0]

    def embedd_mesh_nodes(self):
        """
        Embed static mesh features
        Returns tensor of shape (N_mesh, d_h)
        """
        return self.mesh_embedder(self.mesh_static_features)  # (N_mesh, d_h)

    def process_step(self, mesh_rep):
        """
        Process step of embedd-process-decode framework
        Processes the representation on the mesh, possible in multiple steps

        mesh_rep: has shape (B, N_mesh, d_h)
        Returns mesh_rep: (B, N_mesh, d_h)
        """
        if hasattr(self, "partitioned_processor"):
            if torch.is_grad_enabled() or self.training:
                raise RuntimeError("Full-model partition bridge requires eval() and no_grad()")
            local = self.process_local_mesh(mesh_rep.index_select(-2, self.partition_nodes))
            full = torch.zeros_like(mesh_rep)
            full.index_copy_(-2, self.partition_nodes, local)
            dist.all_reduce(full, op=dist.ReduceOp.SUM)
            return full
        # Embed m2m here first
        batch_size = mesh_rep.shape[0]
        m2m_emb = self.m2m_embedder(self.m2m_features)  # (M_mesh, d_h)
        m2m_emb_expanded = self.expand_to_batch(
            m2m_emb, batch_size
        )  # (B, M_mesh, d_h)

        mesh_rep, _ = self.processor(
            mesh_rep, m2m_emb_expanded
        )  # (B, N_mesh, d_h)
        return mesh_rep
