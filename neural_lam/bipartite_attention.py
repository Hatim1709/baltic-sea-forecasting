"""Sparse attention over a directed edge set between two node sets."""

# Third-party
import torch
import torch_geometric as pyg
from torch import nn
from torch.nn import functional as F

# Local
from . import triton_attention, utils

RESIDUAL_MODES = ("receiver", "aggregate")

# Implementations of the attention aggregation (same function, different
# memory layout; see BipartiteEdgeAttention.__init__, argument backend)
BACKENDS = ("scatter", "csr", "padded", "triton")


def _split_heads(x, num_heads):
    """(..., d) -> (..., H, d_k)"""
    return x.unflatten(-1, (num_heads, x.shape[-1] // num_heads))


def _head_weights(linear, num_heads):
    """Weight of a linear layer (H * d_k, d_in) as (H, d_k, d_in)"""
    return linear.weight.unflatten(0, (num_heads, -1))


def _scores(query, key, scale):
    """Scaled dot products, in at least float32"""
    scores = (query * key).sum(dim=-1) * scale
    return _at_least_float32(scores)


def _at_least_float32(scores):
    # Normalise in at least float32: bf16 is too coarse for the softmax
    if scores.dtype not in (torch.float32, torch.float64):
        scores = scores.float()
    return scores


# The backends differ only in these five operations. A "layout" (dict) holds
# their fixed index tables. Per-edge tensors have shape (..., M, F) for
# "scatter" (edge order as given) and "csr" (edges sorted by receiver), and
# (..., N0, W, F) for "padded" (one row of W slots per receiver).


def _to_edges(x, index, layout):
    """(..., N, F) -> per-edge layout, by row index (None: already per edge)"""
    if index is None:
        return x
    if layout["kind"] == "padded":
        return x.index_select(-2, index.flatten()).unflatten(
            -2, layout["mask"].shape
        )
    return x.index_select(-2, index)


def _gather_send(x, layout):
    """Sender node values (..., N_send, F) to every edge"""
    return _to_edges(x, layout["send"], layout)


def _gather_edge(x, layout):
    """Edge values (..., M, F), given in the original edge order"""
    return _to_edges(x, layout["edge"], layout)


def _gather_rec(x, layout):
    """Receiver node values (..., N_rec, F) to every edge"""
    if layout["kind"] == "padded":  # broadcast over the slots of a row
        return x[..., : layout["mask"].shape[0], :].unsqueeze(-2)
    return x.index_select(-2, layout["rec"])


def _segment(x, counts, reduce):
    """Reduce contiguous segments of dim -2 of x; counts: segment lengths"""
    axis = x.dim() - 2
    lengths = counts.expand(x.shape[:axis] + counts.shape)
    return torch.segment_reduce(
        x, reduce, lengths=lengths, axis=axis, unsafe=True
    )


def _softmax(scores, layout):
    """Softmax of per-edge scores (..., E, H) over the edges into a receiver,
    as torch_geometric.utils.softmax"""
    kind = layout["kind"]
    if kind == "scatter":
        return pyg.utils.softmax(
            scores, layout["rec"], num_nodes=layout["num_rec"], dim=-2
        )
    if kind == "csr":
        counts, receiver = layout["counts"], layout["rec"]
        seg_max = _segment(scores.detach(), counts, "max").index_select(
            -2, receiver
        )
        exp = (scores - seg_max).exp()
        seg_sum = _segment(exp, counts, "sum") + 1e-16
        return exp / seg_sum.index_select(-2, receiver)
    # padded: padding slots are masked out (weight exactly 0). Rows without
    # edges are all -inf: shift them by 0 so that they give 0, not NaN
    scores = scores.masked_fill(~layout["mask"].unsqueeze(-1), float("-inf"))
    seg_max = scores.detach().amax(dim=-2, keepdim=True)
    seg_max = seg_max.masked_fill(seg_max == float("-inf"), 0.0)
    exp = (scores - seg_max).exp()
    return exp / (exp.sum(dim=-2, keepdim=True) + 1e-16)


def _reduce(messages, layout):
    """Sum per-edge messages (..., E, F) per receiver: (..., num_rec, F)"""
    kind, num_rec = layout["kind"], layout["num_rec"]
    if kind == "scatter":
        return messages.new_zeros(
            messages.shape[:-2] + (num_rec, messages.shape[-1])
        ).index_add(-2, layout["rec"], messages)
    if kind == "csr":
        return _segment(messages, layout["counts"], "sum")
    aggr = messages.sum(dim=-2)  # padded: (..., N0, F)
    if aggr.shape[-2] < num_rec:  # receivers without edges at the end
        aggr = F.pad(aggr, (0, 0, 0, num_rec - aggr.shape[-2]))
    return aggr


def _attention(query, key, value, edge_key, edge_value, layout, num_heads,
               scale):
    """
    a_i (..., num_rec, d) from per-node projections query (..., N_rec, d),
    key and value (..., N_send, d) and per-edge projections edge_key and
    edge_value (..., M, d):

        a_i = sum_j softmax_j((q_i . (k_j + E_ji)) / sqrt(d_k)) (v_j + F_ji)
    """
    query = _gather_rec(query, layout)
    key = _gather_send(key, layout) + _gather_edge(edge_key, layout)
    value = _gather_send(value, layout) + _gather_edge(edge_value, layout)
    query, key, value = (
        _split_heads(t, num_heads) for t in (query, key, value)
    )
    alpha = _softmax(_scores(query, key, scale), layout)  # (..., E, H)
    messages = (alpha.to(value.dtype).unsqueeze(-1) * value).flatten(-2)
    return _reduce(messages, layout)


def _attention_associative(
    query, key, value, edge_key, edge_value, send_rep, edge_rep, weights,
    layout, num_heads, scale, raw_values=False,
):
    """
    Same function as _attention, with linear maps moved from edges to nodes
    (associativity of matrix products; the same parameters):

    Edge terms (selected by edge_key=None):
        q_i . (W_E e_ji)       = (W_E^T q_i) . e_ji
        sum_j a_ji W_E' e_ji   = W_E' (sum_j a_ji e_ji)
    Sender terms (selected by key=None):
        q_i . (W_K h_j + b_K)  = (W_K^T q_i) . h_j + q_i . b_K
        sum_j a_ji (W_V h_j + b_V) = W_V (sum_j a_ji h_j) + b_V sum_j a_ji
    all per head. The terms not selected use the per-node / per-edge
    projections as in _attention.

    weights: dict with the linear layers k_proj, v_proj, k_edge, v_edge
    raw_values: return the weighted sums of the raw sender and edge
        representations and the weight sums instead of the values,
        (..., N_rec, H, d_send), (..., N_rec, H, d_edge), (..., N_rec, H),
        for folding W_V, W_E' into the node MLP (value / edge_value unused)
    """
    edge_assoc, sender_assoc = edge_key is None, key is None
    h_edges = e_edges = None
    query = _split_heads(query, num_heads)  # (..., N_rec, H, d_k)
    q_edges = None

    def per_receiver(x):  # (..., N_rec, H, f) -> per edge (..., E, H, f)
        return _gather_rec(x.flatten(-2), layout).unflatten(-1, x.shape[-2:])

    def q_on_edges():
        return per_receiver(query)

    # Scores (..., E, H)
    if sender_assoc:
        k_back = torch.einsum(
            "...hk,hks->...hs",
            query,
            _head_weights(weights["k_proj"], num_heads),
        )  # (..., N_rec, H, d_send)
        h_edges = _gather_send(send_rep, layout)  # (..., E, d_send)
        scores = (per_receiver(k_back) * h_edges.unsqueeze(-2)).sum(dim=-1)
        k_bias = weights["k_proj"].bias
        if k_bias is not None:  # shifts a receiver's scores equally
            shift = (query * k_bias.unflatten(0, (num_heads, -1))).sum(-1)
            scores = scores + _gather_rec(shift, layout)
    elif not edge_assoc:
        # Neither term moved: one dot product with the summed key, as in
        # _attention (keeps one per-edge key for backward, not two)
        q_edges = q_on_edges()
        key = _gather_send(key, layout) + _gather_edge(edge_key, layout)
        scores = (q_edges * _split_heads(key, num_heads)).sum(dim=-1)
    else:
        q_edges = q_on_edges()
        key = _split_heads(_gather_send(key, layout), num_heads)
        scores = (q_edges * key).sum(dim=-1)
    if edge_assoc:
        e_back = torch.einsum(
            "...hk,hke->...he",
            query,
            _head_weights(weights["k_edge"], num_heads),
        )  # (..., N_rec, H, d_edge)
        e_edges = _gather_edge(edge_rep, layout)  # (..., E, d_edge)
        scores = scores + (per_receiver(e_back) * e_edges.unsqueeze(-2)).sum(-1)
    elif sender_assoc:  # (otherwise already in the summed key)
        q_edges = q_on_edges()
        edge_key = _split_heads(_gather_edge(edge_key, layout), num_heads)
        scores = scores + (q_edges * edge_key).sum(dim=-1)
    alpha = _softmax(_at_least_float32(scores * scale), layout)  # (..., E, H)

    def weighted_sum(x):  # per-edge (..., E, f) -> (..., N_rec, H, f)
        messages = alpha.to(x.dtype).unsqueeze(-1) * x.unsqueeze(-2)
        return _reduce(messages.flatten(-2), layout).unflatten(
            -1, (num_heads, -1)
        )

    if raw_values:
        if h_edges is None:
            h_edges = _gather_send(send_rep, layout)
        if e_edges is None:
            e_edges = _gather_edge(edge_rep, layout)
        return (
            weighted_sum(h_edges),
            weighted_sum(e_edges),
            _reduce(alpha, layout),
        )

    # Values (..., N_rec, H, d_k)
    if sender_assoc:
        aggr = torch.einsum(
            "...hs,hks->...hk",
            weighted_sum(h_edges),
            _head_weights(weights["v_proj"], num_heads),
        )
        v_bias = weights["v_proj"].bias
        if v_bias is not None:  # times the sum of the weights (1, or 0)
            alpha_sum = _reduce(alpha, layout)  # (..., N_rec, H)
            aggr = aggr + alpha_sum.to(aggr.dtype).unsqueeze(-1) * (
                v_bias.unflatten(0, (num_heads, -1))
            )
        edge_value_edges = (
            None if edge_assoc else _gather_edge(edge_value, layout)
        )
        if edge_value_edges is not None:
            edge_value_edges = _split_heads(edge_value_edges, num_heads)
            messages = alpha.to(edge_value_edges.dtype).unsqueeze(-1) * (
                edge_value_edges
            )
            aggr = aggr + _reduce(messages.flatten(-2), layout).unflatten(
                -1, (num_heads, -1)
            )
    else:
        value = _gather_send(value, layout)
        if not edge_assoc:
            value = value + _gather_edge(edge_value, layout)
        value = _split_heads(value, num_heads)
        messages = (alpha.to(value.dtype).unsqueeze(-1) * value).flatten(-2)
        aggr = _reduce(messages, layout).unflatten(-1, (num_heads, -1))
    if edge_assoc:
        aggr = aggr + torch.einsum(
            "...he,hke->...hk",
            weighted_sum(e_edges),
            _head_weights(weights["v_edge"], num_heads),
        )
    return aggr.flatten(-2)


def _mlp_after_first_layer(mlp, x):
    """
    The layers of a utils.MLP after its first Linear, applied to x (the
    first Linear's output), exactly as MLP.forward does, including its MC
    dropout on the input of the last Linear.
    """
    layers = list(mlp)
    last_linear = max(
        i for i, layer in enumerate(layers) if isinstance(layer, nn.Linear)
    )
    for i, layer in enumerate(layers[1:], start=1):
        if mlp.mc_dropout_p > 0.0 and i == last_linear:
            x = nn.functional.dropout(x, p=mlp.mc_dropout_p, training=True)
        x = layer(x)
    return x


_COMPILED = {}


def _maybe_compiled(function, enabled):
    """The aggregation function, wrapped in torch.compile if enabled."""
    if not enabled:
        return function
    if function not in _COMPILED:
        # One compiled graph per site shape and grad mode (training,
        # validation): allow more than the default 8 before falling back
        config = torch._dynamo.config  # pylint: disable=protected-access
        for name in ("recompile_limit", "cache_size_limit"):
            if hasattr(config, name):
                setattr(config, name, max(getattr(config, name), 64))
        _COMPILED[function] = torch.compile(function)
    return _COMPILED[function]


class BipartiteEdgeAttention(nn.Module):
    """
    Multi-head attention of receiver nodes over their incoming edges.

    Senders and receivers may be different node sets with different widths
    (cross-attention, e.g. grid to mesh), or the same set passed twice
    (self-attention over graph neighbours). Edge features are read but never
    updated.

    Shapes, with any leading sample dimensions (...):
        send_rep (..., N_send, send_dim)
        rec_rep  (..., N_rec, rec_dim)
        edge_rep (..., M, edge_dim)
        output   (..., N_rec, out_dim)

    out_dim is rec_dim for residual="receiver" and send_dim for
    residual="aggregate", the same rule as FlexibleNet. It is split into
    num_heads heads of width d_k = out_dim / num_heads.

        q_i  = W_Q h_i                                    receiver i
        k_ji = W_K h_j + W_E  e_ji
        v_ji = W_V h_j + W_E' e_ji
        s_ji = q_i . k_ji / sqrt(d_k)
        alpha_ji = softmax of s_ji over the edges into i, per head
        a_i  = concatenated heads of sum_j alpha_ji v_ji

        residual="receiver":   h_i' = h_i + MLP([h_i, a_i])
        residual="aggregate":  h_i' = a_i + MLP([h_i, a_i])

    A receiver without incoming edges gets a_i = 0. Duplicate edges stay
    distinct. The node MLP is the one used by InteractionNet and FlexibleNet
    (LayerNorm on its output).
    """

    # pylint: disable-next=too-many-arguments
    def __init__(
        self,
        edge_index,
        send_dim,
        rec_dim,
        edge_dim,
        num_heads,
        hidden_layers=1,
        num_rec=None,
        residual="receiver",
        key_bias=False,
        value_bias=False,
        return_edges=False,
        backend="scatter",
        compile_aggregation=False,
        edge_assoc=False,
        sender_assoc=False,
        fold_value=False,
    ):
        """
        edge_index: (2, M), row 0 indexes senders and row 1 receivers, both
            starting at 0
        send_dim, rec_dim, edge_dim: widths of the three inputs
        num_heads: number of attention heads, must divide out_dim
        hidden_layers: number of hidden layers in the node MLP
        num_rec: number of receiver nodes. If given, forward checks it. If
            None, the number of rows of rec_rep is used, so receivers without
            incoming edges are handled either way.
        residual: "receiver" or "aggregate", see class docstring
        key_bias: bias on W_K. It shifts all scores of a receiver equally,
            so the softmax cancels it; only for parameter compatibility.
        value_bias: bias on W_V. Adds the same vector to every a_i.
        return_edges: return (rec_rep, edge_rep) with edge_rep unchanged, as
            expected by utils.make_gnn_seq
        backend: implementation of the attention aggregation. All compute
            the same function; they differ in memory layout and speed, and
            their results differ only by floating-point rounding.
            "scatter" (default): gather per edge, scatter softmax, index_add.
            "csr": edges sorted by receiver, segment reductions.
            "padded": incoming edges in a padded row per receiver, dense
                softmax and sum; costs (max in-degree / mean in-degree)
                times the per-edge memory.
            "triton": fused GPU kernels (neural_lam/triton_attention.py):
                online softmax per receiver, nothing stored per edge for
                the backward pass. Needs Triton and a CUDA device. Supports
                the default, edge_assoc, and edge_assoc + sender_assoc;
                compile_aggregation does not apply.
        compile_aggregation: wrap the aggregation in torch.compile (fuses
            the element-wise operations; same function)
        edge_assoc: apply the edge projections W_E, W_E' per receiver
            instead of per edge (associativity, same function and
            parameters): q_i . W_E e_ji = (W_E^T q_i) . e_ji and
            sum_j a_ji W_E' e_ji = W_E' sum_j a_ji e_ji. Per-edge work drops
            from ~2 * edge_dim * out_dim to ~2 * H * edge_dim. Keeps the
            back-projected query (H * edge_dim) per edge for the backward
            pass, so it can need more activation memory.
        sender_assoc: the same for the sender projections W_K, W_V:
            projects receivers instead of senders (fewer nodes at e.g. grid
            to mesh). Only use with 1-2 heads: per edge it works on H copies
            of the sender representation (H * send_dim), so per-edge work
            and memory grow with the number of heads.
        fold_value: where a_i only enters the node MLP (residual
            "receiver"), fold the value projections into its first layer:
            W_1a (W_V u + W_E' w) = (W_1a W_V) u + (W_1a W_E') w with the
            weighted sums u, w of the raw sender and edge representations.
            The products are formed from the parameters in every forward
            pass, so it is the same function with the same parameters (also
            in training); the per-node V projection and the per-edge W_E'
            projection disappear. Only with 1-2 heads (the MLP input grows
            to H * send_dim). No effect at residual "aggregate" sites. With
            the triton backend it needs edge_assoc.
        """
        super().__init__()
        if residual not in RESIDUAL_MODES:
            raise ValueError(f"Unknown residual mode: {residual}")
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape (2, M)")
        if backend not in BACKENDS:
            raise ValueError(f"Unknown attention backend: {backend}")

        out_dim = rec_dim if residual == "receiver" else send_dim
        if out_dim % num_heads != 0:
            raise ValueError(
                f"Output width {out_dim} is not divisible by "
                f"{num_heads} attention heads"
            )

        self.residual = residual
        self.backend = backend
        self.compile_aggregation = compile_aggregation
        self.edge_assoc = edge_assoc
        self.sender_assoc = sender_assoc
        # a_i is part of the output with residual "aggregate": nothing to fold
        self.fold_value = fold_value and residual == "receiver"
        self.return_edges = return_edges
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads
        self.scale = self.head_dim**-0.5

        # Smallest node counts that the edge list is valid for
        has_edges = edge_index.numel() > 0
        self.min_send = int(edge_index[0].max()) + 1 if has_edges else 0
        self.min_rec = int(edge_index[1].max()) + 1 if has_edges else 0
        self.num_rec = None if num_rec is None else int(num_rec)
        if self.num_rec is not None and self.num_rec < self.min_rec:
            raise ValueError("edge_index has a receiver index >= num_rec")

        # Follows module.to(device), but is not a learned state
        self.register_buffer(
            "edge_index", edge_index.detach().clone(), persistent=False
        )

        self.q_proj = nn.Linear(rec_dim, out_dim)
        self.k_proj = nn.Linear(send_dim, out_dim, bias=key_bias)
        self.v_proj = nn.Linear(send_dim, out_dim, bias=value_bias)
        self.k_edge = nn.Linear(edge_dim, out_dim, bias=False)
        self.v_edge = nn.Linear(edge_dim, out_dim, bias=False)

        self.aggr_mlp = utils.make_mlp(
            [rec_dim + out_dim] + [out_dim] * (hidden_layers + 1)
        )

        # If no receiver has more than one incoming edge (e.g. the down
        # edges of a hierarchy, where every node has exactly one parent), the
        # softmax over the edges into a receiver is exactly 1. The scores then
        # cannot change the output, so forward skips queries, keys and the
        # softmax. Those parameters stay (same initialisation and state_dict
        # as the general case) but are frozen: they would only get exactly
        # zero gradients, and DDP requires a gradient for every trainable
        # parameter.
        in_degree = torch.bincount(edge_index[1]) if has_edges else None
        self.single_edge = not has_edges or int(in_degree.max()) <= 1
        if self.single_edge:
            for layer in (self.q_proj, self.k_proj, self.k_edge):
                layer.requires_grad_(False)
        self.set_backend(backend)

    def set_backend(self, backend):
        """
        Select the aggregation backend (also after construction, e.g. to
        compare backends on one model). All backends compute the same
        function with the same parameters.
        """
        if backend not in BACKENDS:
            raise ValueError(f"Unknown attention backend: {backend}")
        if backend == "triton" and self.sender_assoc and not self.edge_assoc:
            raise ValueError(
                "The triton backend supports sender_assoc only together "
                "with edge_assoc"
            )
        if backend == "triton" and self.fold_value and not self.edge_assoc:
            raise ValueError(
                "The triton backend supports fold_value only together with "
                "edge_assoc"
            )
        self.backend = backend
        if not self.single_edge and backend != "scatter":
            self._register_index_tables(self.edge_index, backend)

    def _register_index_tables(self, edge_index, backend):
        """Fixed index tables of the csr, padded and triton backends (not
        saved). Built on the CPU, kept on the device of edge_index."""
        device = edge_index.device
        sender, receiver = edge_index.cpu()
        order = torch.argsort(receiver, stable=True)
        counts = torch.bincount(receiver, minlength=self.min_rec)

        def buffer(name, tensor):
            if tensor is not None:
                tensor = tensor.to(device)
            self.register_buffer(name, tensor, persistent=False)

        if backend == "triton":
            buffer(
                "tri_rowptr",
                torch.cat((torch.zeros(1, dtype=torch.long), counts.cumsum(0))),
            )
            buffer("tri_col", sender[order].contiguous())
            buffer("tri_eid", order.contiguous())
            self.max_in_degree = int(counts.max())
        elif backend == "csr":
            is_sorted = torch.equal(order, torch.arange(len(order)))
            buffer("csr_perm", None if is_sorted else order)
            buffer("csr_sender", sender[order])
            buffer("csr_receiver", receiver[order])
            buffer("csr_counts", counts)
        else:
            # Slot of every edge within its receiver's row
            starts = torch.cumsum(counts, 0) - counts
            sorted_receiver = receiver[order]
            slot = torch.arange(len(order)) - starts[sorted_receiver]
            width = int(counts.max())
            pad_edge = torch.zeros(self.min_rec, width, dtype=torch.long)
            pad_mask = torch.zeros(self.min_rec, width, dtype=torch.bool)
            pad_edge[sorted_receiver, slot] = order
            pad_mask[sorted_receiver, slot] = True
            buffer("pad_edge", pad_edge)
            buffer("pad_mask", pad_mask)
            buffer("pad_sender", sender[pad_edge])  # slots: any valid sender

    def forward(self, send_rep, rec_rep, edge_rep, emb=None):
        """
        send_rep: (..., N_send, send_dim), sender node representations
        rec_rep: (..., N_rec, rec_dim), receiver node representations
        edge_rep: (..., M, edge_dim), edge representations
        emb: unused, present for call-compatibility with the other GNN layers

        Returns:
        rec_rep: (..., N_rec, out_dim), updated receiver representations
        (if return_edges) edge_rep: the unchanged input edge representations
        """
        num_rec = rec_rep.shape[-2]
        if self.num_rec is not None and num_rec != self.num_rec:
            raise ValueError(
                f"Expected {self.num_rec} receiver nodes, got {num_rec}"
            )
        if num_rec < self.min_rec or send_rep.shape[-2] < self.min_send:
            raise ValueError("edge_index has an index outside the given nodes")

        sender, receiver = self.edge_index

        if self.fold_value:
            if self.single_edge:
                sums = self._single_edge_raw_sums(send_rep, edge_rep, num_rec)
            else:
                sums = self._aggregate(send_rep, rec_rep, edge_rep, num_rec)
            update = self._folded_mlp(rec_rep, *sums)
            new_rec_rep = rec_rep + update  # residual "receiver"
            if self.return_edges:
                return new_rec_rep, edge_rep
            return new_rec_rep

        if self.single_edge:
            # Softmax over at most one edge is exactly 1: messages = values
            messages = self.v_proj(send_rep).index_select(-2, sender)
            messages = messages + self.v_edge(edge_rep)
            aggr = messages.new_zeros(
                messages.shape[:-2] + (num_rec, self.out_dim)
            ).index_add(-2, receiver, messages)  # (..., N_rec, out_dim)
        else:
            aggr = self._aggregate(send_rep, rec_rep, edge_rep, num_rec)

        update = self.aggr_mlp(torch.cat((rec_rep, aggr), dim=-1), emb)
        if self.residual == "receiver":
            new_rec_rep = rec_rep + update
        else:
            new_rec_rep = aggr + update

        if self.return_edges:
            return new_rec_rep, edge_rep
        return new_rec_rep

    def _layout(self, num_rec):
        """Index tables of the selected backend, see _to_edges"""
        if self.backend == "scatter":
            sender, receiver = self.edge_index
            return {"kind": "scatter", "send": sender, "rec": receiver,
                    "edge": None, "num_rec": num_rec}
        if self.backend == "csr":
            counts = self.csr_counts
            if counts.numel() < num_rec:  # receivers without edges at the end
                counts = F.pad(counts, (0, num_rec - counts.numel()))
            return {"kind": "csr", "send": self.csr_sender,
                    "rec": self.csr_receiver, "edge": self.csr_perm,
                    "counts": counts, "num_rec": num_rec}
        return {"kind": "padded", "send": self.pad_sender, "rec": None,
                "edge": self.pad_edge, "mask": self.pad_mask,
                "num_rec": num_rec}

    def _aggregate(self, send_rep, rec_rep, edge_rep, num_rec):
        """
        a_i for every receiver: (..., num_rec, out_dim).

        Projects per node and per edge (the matrix products), then runs the
        attention with the selected backend. With edge_assoc / sender_assoc
        the corresponding projections are applied inside, after moving them
        from the edges to the receivers.
        """
        if self.backend == "triton":
            return self._aggregate_triton(send_rep, rec_rep, edge_rep, num_rec)
        layout = self._layout(num_rec)
        query = self.q_proj(rec_rep)
        if not (self.edge_assoc or self.sender_assoc or self.fold_value):
            function = _maybe_compiled(_attention, self.compile_aggregation)
            return function(
                query,
                self.k_proj(send_rep),
                self.v_proj(send_rep),
                self.k_edge(edge_rep),
                self.v_edge(edge_rep),
                layout,
                self.num_heads,
                self.scale,
            )

        # With fold_value the values are not projected at all
        fold = self.fold_value
        if self.sender_assoc:
            key = value = None
        else:
            key = self.k_proj(send_rep)
            value = None if fold else self.v_proj(send_rep)
        if self.edge_assoc:
            edge_key = edge_value = None
        else:
            edge_key = self.k_edge(edge_rep)
            edge_value = None if fold else self.v_edge(edge_rep)
        weights = {
            "k_proj": self.k_proj,
            "v_proj": self.v_proj,
            "k_edge": self.k_edge,
            "v_edge": self.v_edge,
        }
        function = _maybe_compiled(
            _attention_associative, self.compile_aggregation
        )
        return function(
            query, key, value, edge_key, edge_value, send_rep, edge_rep,
            weights, layout, self.num_heads, self.scale, fold,
        )

    def _aggregate_triton(self, send_rep, rec_rep, edge_rep, num_rec):
        """
        _aggregate with the fused kernels. The same projections as the other
        backends (and, with edge_assoc / sender_assoc, the same moves of
        projections to the receivers); the kernel does gather, softmax and
        weighted sums.
        """
        heads = self.num_heads
        rowptr = self.tri_rowptr
        if rowptr.numel() - 1 < num_rec:  # receivers without edges at the end
            rowptr = torch.cat(
                (rowptr, rowptr[-1:].expand(num_rec + 1 - rowptr.numel()))
            )
        lead = rec_rep.shape[:-2]

        def batched(x, n_heads):  # (..., N, n_heads * f) -> (B, N, H, f)
            return x.reshape(-1, x.shape[-2], n_heads, x.shape[-1] // n_heads)

        query = _split_heads(self.q_proj(rec_rep), heads)  # (..., N, H, d_k)
        if self.sender_assoc:  # (with edge_assoc, checked in __init__)
            kernel_query = torch.einsum(
                "...hk,hks->...hs",
                query,
                _head_weights(self.k_proj, heads),
            )  # (..., N, H, d_send)
            key = value = batched(send_rep, 1)  # shared by all heads
        else:
            kernel_query = query
            key = batched(self.k_proj(send_rep), heads)
            value = (
                batched(send_rep, 1)  # raw, shared by all heads
                if self.fold_value
                else batched(self.v_proj(send_rep), heads)
            )
        if self.edge_assoc:
            edge_key = edge_value = None
            r = torch.einsum(
                "...hk,hke->...he", query, _head_weights(self.k_edge, heads)
            )  # (..., N, H, d_edge)
            r = r.reshape((-1,) + r.shape[-3:])
            e = edge_rep.reshape(-1, *edge_rep.shape[-2:])
        else:
            edge_key = batched(self.k_edge(edge_rep), heads)
            edge_value = batched(self.v_edge(edge_rep), heads)
            r = e = None

        out, edge_out = triton_attention.fused_edge_attention(
            kernel_query.reshape((-1,) + kernel_query.shape[-3:]),
            key, value, edge_key, edge_value, r, e,
            rowptr, self.tri_col, self.tri_eid, self.scale,
            self.max_in_degree,
        )  # (B, N, H, d_value), (B, N, H, d_edge)

        if self.fold_value:  # raw weighted sums (edge_assoc, see __init__)
            has_edges = (rowptr[1:] > rowptr[:-1]).to(out.dtype)
            alpha_sum = has_edges[None, :, None].expand(out.shape[:3])
            return tuple(
                x.reshape(lead + x.shape[1:])
                for x in (out, edge_out, alpha_sum)
            )
        if self.sender_assoc:
            aggr = torch.einsum(
                "bnhs,hks->bnhk", out, _head_weights(self.v_proj, heads)
            )
            if self.v_proj.bias is not None:
                # b_V times the sum of the weights: 1 for receivers with
                # incoming edges, 0 otherwise
                has_edges = (rowptr[1:] > rowptr[:-1]).to(aggr.dtype)
                aggr = aggr + has_edges[:, None, None] * self.v_proj.bias.view(
                    heads, -1
                ).to(aggr.dtype)
            if self.k_proj.bias is not None:
                # Cancelled by the softmax; kept in the graph with a zero
                # gradient (DDP needs one for every parameter)
                aggr = aggr + 0 * self.k_proj.bias.sum()
        else:
            aggr = out
        if self.edge_assoc:
            aggr = aggr + torch.einsum(
                "bnhe,hke->bnhk",
                edge_out,
                _head_weights(self.v_edge, heads),
            )
        return aggr.reshape(lead + (num_rec, self.out_dim))

    def _single_edge_raw_sums(self, send_rep, edge_rep, num_rec):
        """
        fold_value at a single-edge site: the weight of the one incoming
        edge is 1, so the weighted sums are the edge's sender and edge
        representations (0 for receivers without edges), for every head.
        """
        sender, receiver = self.edge_index
        heads = self.num_heads

        def to_receivers(x):  # per edge (..., M, f) -> (..., N_rec, H, f)
            out = x.new_zeros(x.shape[:-2] + (num_rec, x.shape[-1]))
            out = out.index_add(-2, receiver, x)
            return out.unsqueeze(-2).expand(out.shape[:-1] + (heads,) + (
                out.shape[-1],))

        h_sum = to_receivers(send_rep.index_select(-2, sender))
        e_sum = to_receivers(edge_rep)
        ones = edge_rep.new_ones(edge_rep.shape[:-1] + (1,))
        alpha_sum = to_receivers(ones)[..., 0]  # (..., N_rec, H): 1 or 0
        return h_sum, e_sum, alpha_sum

    def _folded_mlp(self, rec_rep, h_sum, e_sum, alpha_sum):
        """
        Node MLP applied to [h_i ; a_i] with the value projections folded
        into its first layer:

            a_i = concat_h (W_V[h] u_h + W_E'[h] w_h + b_V[h] s_h)
            W_1 [h_i ; a_i] + b_1
                = W_1h h_i + b_1 + sum_h (W_1a[h] W_V[h]) u_h
                  + (W_1a[h] W_E'[h]) w_h + (W_1a[h] b_V[h]) s_h

        h_sum, e_sum: weighted sums u, w (..., N_rec, H, d_send / d_edge);
        alpha_sum: weight sums s (..., N_rec, H). The products are formed
        from the current parameters, so gradients reach W_1, W_V and W_E'.
        """
        heads = self.num_heads
        first = self.aggr_mlp[0]
        rec_dim = first.in_features - self.out_dim
        w_rec = first.weight[:, :rec_dim]
        w_a = first.weight[:, rec_dim:].unflatten(1, (heads, -1))  # (o, H, k)
        w_send = torch.einsum(
            "ohk,hks->ohs", w_a, _head_weights(self.v_proj, heads)
        ).flatten(1)  # (o, H * d_send)
        w_edge = torch.einsum(
            "ohk,hke->ohe", w_a, _head_weights(self.v_edge, heads)
        ).flatten(1)  # (o, H * d_edge)
        z = nn.functional.linear(rec_rep, w_rec, first.bias)
        z = z + nn.functional.linear(h_sum.flatten(-2), w_send)
        z = z + nn.functional.linear(e_sum.flatten(-2), w_edge)
        if self.v_proj.bias is not None:
            w_bias = torch.einsum(
                "ohk,hk->ho", w_a, self.v_proj.bias.unflatten(0, (heads, -1))
            )  # (H, o)
            z = z + alpha_sum.to(z.dtype) @ w_bias.to(z.dtype)
        return _mlp_after_first_layer(self.aggr_mlp, z)
