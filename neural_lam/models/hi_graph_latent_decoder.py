# Third-party
from torch import nn

# First-party
from neural_lam.attention_sites import SiteBuilder
from neural_lam.models.base_graph_latent_decoder import BaseGraphLatentDecoder


class HiGraphLatentDecoder(BaseGraphLatentDecoder):
    """
    Decoder that maps grid input + latent variable on mesh to prediction on grid
    Uses hierarchical graph
    """

    def __init__(
        self,
        g2m_edge_index,
        m2m_edge_index,
        m2g_edge_index,
        mesh_up_edge_index,
        mesh_down_edge_index,
        hidden_dim,
        hidden_dim_grid,
        hidden_dim_mesh_nodes,
        hidden_dim_edge,
        latent_dim,
        output_dim,
        intra_level_layers,
        hidden_layers=1,
        output_std=True,
        num_grid_con_mesh_nodes=None,
        num_interior_nodes=None,
        intra_layer_type="interaction",
        attention_heads=None,
        attention_sites=(),
        attention_backend="scatter",
        attention_compile=False,
        attention_edge_assoc=False,
        attention_sender_assoc=False,
        attention_fold_value=False,
    ):
        super().__init__(
            hidden_dim,
            hidden_dim_grid,
            latent_dim,
            output_dim,
            hidden_layers,
            output_std,
        )

        # Builds the original layers, or attention at the sites listed in
        # attention_sites ("decoder.g2m", "decoder.intra", ...)
        sites = SiteBuilder(
            "decoder",
            hidden_layers=hidden_layers,
            attention_sites=attention_sites,
            attention_heads=attention_heads,
            attention_backend=attention_backend,
            attention_compile=attention_compile,
            attention_edge_assoc=attention_edge_assoc,
            attention_sender_assoc=attention_sender_assoc,
            attention_fold_value=attention_fold_value,
        )

        # GNN from grid to mesh
        self.g2m_gnn = sites.g2m(
            g2m_edge_index,
            send_dim=hidden_dim_grid,
            rec_dim=hidden_dim_mesh_nodes,
            edge_dim=hidden_dim_edge,
            num_rec=num_grid_con_mesh_nodes,
        )
        # GNN from mesh to grid
        self.m2g_gnn = sites.m2g(
            m2g_edge_index,
            send_dim=hidden_dim_grid,
            rec_dim=hidden_dim_grid,
            edge_dim=hidden_dim_edge,
            num_rec=num_interior_nodes,
        )

        # GNNs going up through mesh levels
        # Note: By default we keep these as InteractionNets
        self.mesh_up_gnns = nn.ModuleList(
            [
                sites.up(edge_index, hidden_dim)
                for edge_index in mesh_up_edge_index
            ]
        )
        # GNNs going down through mesh levels
        self.mesh_down_gnns = nn.ModuleList(
            [
                sites.down(edge_index, hidden_dim)
                for edge_index in mesh_down_edge_index
            ]
        )
        # GNNs applied on intra-level in-between up and down propagation
        # Identity mappings if intra_level_layers = 0
        self.intra_up_gnns = nn.ModuleList(
            [
                sites.intra(
                    edge_index,
                    intra_level_layers,
                    hidden_dim,
                    layer_type=intra_layer_type,
                    layer_heads=attention_heads,
                )
                for edge_index in m2m_edge_index
            ]
        )
        self.intra_down_gnns = nn.ModuleList(
            [
                sites.intra(
                    edge_index,
                    intra_level_layers,
                    hidden_dim,
                    layer_type=intra_layer_type,
                    layer_heads=attention_heads,
                )
                for edge_index in list(m2m_edge_index)[:-1]
                # Not needed for level L
            ]
        )

        # Projections between grid and mesh hidden dims
        self.pre_mesh_proj = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_dim_grid, hidden_dim)
        )

        self.post_mesh_proj = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_dim, hidden_dim_grid)
        )

    def mesh_latent_independent(self, original_grid_rep, graph_emb):
        """
        Mesh processing up to the last up GNN, which is where the latent
        variable enters: grid to mesh, intra-level processing on levels
        1 to L-1 and the up GNNs between them. Depends only on the grid input.

        Returns dict with
            current: input to the last up GNN (B, num_mesh_nodes[L-1], d_h)
            mesh_level_reps, m2m_level_reps: representations of levels 1 to
                L-1 kept for the residual connections of the down pass
        """
        # Map to bottom mesh level
        current_mesh_rep = self.g2m_gnn(
            original_grid_rep, graph_emb["mesh"][0], graph_emb["g2m"]
        )  # (B, num_mesh_nodes[0], d_h)

        current_mesh_rep = self.pre_mesh_proj(current_mesh_rep)
        # Up hierarchy
        # Run intra-level processing before propagating up
        mesh_level_reps = []
        m2m_level_reps = []
        num_up = len(self.mesh_up_gnns)
        for level, (
            up_gnn,
            intra_gnn_seq,
            mesh_up_level_rep,
            m2m_level_rep,
            mesh_level_rep,
        ) in enumerate(
            zip(
                self.mesh_up_gnns,
                self.intra_up_gnns[:-1],
                graph_emb["mesh_up"],
                graph_emb["m2m"][:-1],
                # Last propagation up combines with latent representation
                graph_emb["mesh"][1:-1] + [None],
            )
        ):  # Loop goes L-1 times, from intra-level processing at l=1 to l=L-1
            # Run intra-level processing on level l
            new_mesh_rep, new_m2m_rep = intra_gnn_seq(
                current_mesh_rep, m2m_level_rep
            )  # (B, num_mesh_nodes[l], d_h)

            # Store representation for this level for downward pass
            mesh_level_reps.append(new_mesh_rep)  # Will append L-1 times
            m2m_level_reps.append(new_m2m_rep)

            if level < num_up - 1:
                # Apply up GNN, don't need to store these reps.
                current_mesh_rep = up_gnn(
                    new_mesh_rep, mesh_level_rep, mesh_up_level_rep
                )  # (B, num_mesh_nodes[l], d_h)
            else:
                # The last up GNN needs the latent: done in combine_with_latent
                current_mesh_rep = new_mesh_rep

        return {
            "current": current_mesh_rep,
            "mesh_level_reps": mesh_level_reps,
            "m2m_level_reps": m2m_level_reps,
        }

    def combine_with_latent(
        self,
        original_grid_rep,
        latent_rep,
        residual_grid_rep,
        graph_emb,
        mesh_prefix=None,
    ):
        """
        Combine the grid representation with representation of latent variable.
        The output should be on the grid again.

        original_grid_rep: (B, num_grid_nodes, d_h)
        latent_rep: (B, num_mesh_nodes, d_h)
        residual_grid_rep: (B, num_grid_nodes, d_h)
        mesh_prefix: output of mesh_latent_independent, if already computed

        Returns:
        grid_rep: (B, num_grid_nodes, d_h)
        """
        if mesh_prefix is None:
            mesh_prefix = self.mesh_latent_independent(
                original_grid_rep, graph_emb
            )
        current_mesh_rep = mesh_prefix["current"]
        mesh_level_reps = mesh_prefix["mesh_level_reps"]
        m2m_level_reps = mesh_prefix["m2m_level_reps"]

        if self.mesh_up_gnns:
            # Last propagation up combines with latent representation
            current_mesh_rep = self.mesh_up_gnns[-1](
                current_mesh_rep, latent_rep, graph_emb["mesh_up"][-1]
            )  # (B, num_mesh_nodes[L], d_h)

        # Run intra-level processing for highest mesh level
        current_mesh_rep, _ = self.intra_up_gnns[-1](
            current_mesh_rep, graph_emb["m2m"][-1]
        )  # (B, num_mesh_nodes[L], d_h)

        # Down hierarchy
        # Propagate down before running intra-level processing
        for (
            down_gnn,
            intra_gnn_seq,
            mesh_down_level_rep,
            m2m_level_rep,
            mesh_level_rep,
        ) in zip(
            reversed(self.mesh_down_gnns),
            reversed(self.intra_down_gnns),
            reversed(graph_emb["mesh_down"]),
            reversed(m2m_level_reps),  # Residual connections to up pass
            reversed(mesh_level_reps),  # ^
        ):  # Loop goes L-1 times, from intra level processing at l=L-1 to l=1
            # Apply down GNN, don't need to store these reps.
            new_mesh_rep = down_gnn(
                current_mesh_rep, mesh_level_rep, mesh_down_level_rep
            )  # (B, num_mesh_nodes[l], d_h)

            # Run same level processing on level l
            current_mesh_rep, _ = intra_gnn_seq(
                new_mesh_rep, m2m_level_rep
            )  # (B, num_mesh_nodes[l], d_h)

        current_mesh_rep = self.post_mesh_proj(current_mesh_rep)

        # Map back to grid
        grid_rep = self.m2g_gnn(
            current_mesh_rep, residual_grid_rep, graph_emb["m2g"]
        )  # (B, num_mesh_nodes[0], d_h)

        return grid_rep
