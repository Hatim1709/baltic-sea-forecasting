# Third-party
from torch import nn

# First-party
from neural_lam import utils


class BaseGraphLatentDecoder(nn.Module):
    """
    Decoder that maps grid input + latent variable on mesh to prediction on grid
    """

    def __init__(
        self,
        hidden_dim,
        hidden_dim_grid,
        latent_dim,
        output_dim,
        hidden_layers=1,
        output_std=True,
    ):
        super().__init__()

        # MLP for residual mapping of grid rep.
        self.grid_update_mlp = utils.make_mlp(
            [hidden_dim_grid] * (hidden_layers + 2)
        )

        # Embedder for latent variable
        self.latent_embedder = utils.make_mlp(
            [latent_dim] + [hidden_dim] * (hidden_layers + 1)
        )

        # Either output input-dependent per-grid-node std or
        # use common per-variable std
        self.output_std = output_std
        if self.output_std:
            output_dim = 2 * output_dim

        # Mapping to parameters of state distribution
        self.param_map = utils.make_mlp(
            [hidden_dim_grid] * (hidden_layers + 1) + [output_dim],
            layer_norm=False,
        )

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
        residual_grid_rep: (B, num_grid_nodes, d_h)
        """
        raise NotImplementedError("combine_with_latent not implemented")

    def mesh_latent_independent(self, original_grid_rep, graph_emb):
        """
        The part of combine_with_latent that does not depend on the latent
        variable (None if there is none to separate)
        """
        return None

    def latent_independent(self, grid_rep, grid_rep_interior, graph_emb):
        """
        Everything the decoder computes before the latent variable enters.
        It depends only on the previous states (and forcing), so samples
        with the same previous states can share it: pass it as prefix to
        forward.
        """
        # Residual MLP for grid representation
        residual_grid_rep = grid_rep_interior + self.grid_update_mlp(
            grid_rep_interior
        )  # (B, num_grid_nodes, d_h)
        return {
            "residual_grid_rep": residual_grid_rep,
            "mesh": self.mesh_latent_independent(grid_rep, graph_emb),
        }

    def forward(
        self,
        grid_rep,
        grid_rep_interior,
        latent_samples,
        last_state,
        graph_emb,
        prefix=None,
    ):
        """
        Compute prediction (mean and std.-dev.) of next weather state

        grid_rep: (B, num_grid_nodes, d_h)
        latent_samples: (B, N_mesh, d_latent)
        last_state: (B, num_grid_nodes, d_state)
        graph_emb: dict with graph embedding vectors, entries at least
            g2m: (B, M_g2m, d_h)
            m2m: (B, M_g2m, d_h)
            m2g: (B, M_m2g, d_h)
        prefix: output of latent_independent for these inputs, if already
            computed (shared between samples with the same previous states)

        Returns:
        mean: (B, N_mesh, d_latent), predicted mean
        std: (B, N_mesh, d_latent), predicted std.-dev.
        """

        # To mesh
        latent_emb = self.latent_embedder(latent_samples)  # (B, N_mesh, d_h)

        if prefix is None:
            prefix = self.latent_independent(
                grid_rep, grid_rep_interior, graph_emb
            )

        combined_grid_rep = self.combine_with_latent(
            grid_rep,
            latent_emb,
            prefix["residual_grid_rep"],
            graph_emb,
            mesh_prefix=prefix["mesh"],
        )

        state_params = self.param_map(
            combined_grid_rep
        )  # (B, N_mesh, d_state_params)

        if self.output_std:
            mean_delta, std_raw = state_params.chunk(
                2, dim=-1
            )  # (B, num_grid_nodes, d_state),(B, num_grid_nodes, d_state)
            # pylint: disable-next=not-callable
            pred_std = nn.functional.softplus(std_raw)  # positive std.
        else:
            mean_delta = state_params  # (B, num_grid_nodes, d_state)
            pred_std = None

        # TODO: This should be wrapped in --pred_residual
        pred_mean = last_state + mean_delta

        return pred_mean, pred_std
