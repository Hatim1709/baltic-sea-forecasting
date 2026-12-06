"""Sparse attention over a directed edge set between two node sets."""

# Third-party
import torch
import torch_geometric as pyg
from torch import nn
from torch.nn import functional as F

# Local
from . import utils

EDGE_MODES = ("key_value", "bias")
RESIDUAL_MODES = ("receiver", "aggregate")

# Implementations of the attention aggregation (same function, different
# memory layout; see BipartiteEdgeAttention.__init__, argument backend)
BACKENDS = ("scatter", "csr", "padded")


def _split_heads(x, num_heads):
    """(..., d) -> (..., H, d_k)"""
    return x.unflatten(-1, (num_heads, x.shape[-1] // num_heads))


def _scores(query, key, edge_bias, scale):
    """Scaled dot products (+ score bias), in at least float32"""
    scores = (query * key).sum(dim=-1) * scale
    if edge_bias is not None:
        scores = scores + edge_bias
    # Normalise in at least float32: bf16 is too coarse for the softmax
    if scores.dtype not in (torch.float32, torch.float64):
        scores = scores.float()
    return scores


def _scatter_aggregate(
    query, key, value, edge_key, edge_value, edge_bias,
    sender, receiver, num_rec, num_heads, scale,
):
    """
    Original implementation: gather both ends of every edge, softmax by
    scatter over the receiver index, sum the messages with index_add.

    query: (..., N_rec, d), key and value: (..., N_send, d) per node
    edge_key, edge_value: (..., M, d) or None; edge_bias: (..., M, H) or None
    Returns a: (..., num_rec, d)
    """
    query = query.index_select(-2, receiver)
    key = key.index_select(-2, sender)
    value = value.index_select(-2, sender)
    if edge_key is not None:
        key = key + edge_key
        value = value + edge_value
    query, key, value = (
        _split_heads(t, num_heads) for t in (query, key, value)
    )

    scores = _scores(query, key, edge_bias, scale)  # (..., M, H)
    alpha = pyg.utils.softmax(
        scores, receiver, num_nodes=num_rec, dim=-2
    )  # sums to 1 over the edges into each receiver

    messages = (alpha.to(value.dtype).unsqueeze(-1) * value).flatten(-2)
    return messages.new_zeros(
        messages.shape[:-2] + (num_rec, messages.shape[-1])
    ).index_add(-2, receiver, messages)


def _segment(x, counts, reduce):
    """Reduce contiguous segments of dim -2 of x; counts: segment lengths"""
    axis = x.dim() - 2
    lengths = counts.expand(x.shape[:axis] + counts.shape)
    return torch.segment_reduce(
        x, reduce, lengths=lengths, axis=axis, unsafe=True
    )


def _csr_aggregate(
    query, key, value, edge_key, edge_value, edge_bias,
    sender, receiver, perm, counts, num_rec, num_heads, scale,
):
    """
    Same function as _scatter_aggregate, with the edges sorted by receiver
    (CSR): the per-receiver max, sum and aggregation are segment reductions
    over contiguous ranges instead of scatters with atomic additions.

    sender, receiver: endpoints of the edges in sorted order
    perm: original index of each sorted edge (None if already sorted)
    counts: number of incoming edges per receiver
    """
    if counts.numel() < num_rec:  # receivers without edges at the end
        counts = F.pad(counts, (0, num_rec - counts.numel()))
    query = query.index_select(-2, receiver)
    key = key.index_select(-2, sender)
    value = value.index_select(-2, sender)
    if perm is not None:
        edge_key, edge_value, edge_bias = (
            None if t is None else t.index_select(-2, perm)
            for t in (edge_key, edge_value, edge_bias)
        )
    if edge_key is not None:
        key = key + edge_key
        value = value + edge_value
    query, key, value = (
        _split_heads(t, num_heads) for t in (query, key, value)
    )

    scores = _scores(query, key, edge_bias, scale)  # (..., M, H)
    # Softmax per receiver, as in torch_geometric.utils.softmax
    seg_max = _segment(scores.detach(), counts, "max").index_select(
        -2, receiver
    )
    exp = (scores - seg_max).exp()
    seg_sum = (_segment(exp, counts, "sum") + 1e-16).index_select(-2, receiver)
    alpha = exp / seg_sum

    messages = (alpha.to(value.dtype).unsqueeze(-1) * value).flatten(-2)
    return _segment(messages, counts, "sum")


def _padded_aggregate(
    query, key, value, edge_key, edge_value, edge_bias,
    pad_sender, pad_edge, pad_mask, num_rec, num_heads, scale,
):
    """
    Same function as _scatter_aggregate, with each receiver's incoming edges
    in a padded row of fixed width W (the largest in-degree). Everything after
    the gather is dense per receiver: no scatter at all. Padding slots are
    masked out of the softmax (weight exactly 0).

    pad_sender, pad_edge: (N0, W) sender and edge index of every slot
    pad_mask: (N0, W), True for real edges. N0 is the highest receiver index
        + 1; receivers beyond it have no edges.
    """
    num_slots, width = pad_mask.shape

    def per_slot(x, index):  # (..., N, d) -> (..., N0, W, d)
        return x.index_select(-2, index.flatten()).unflatten(
            -2, (num_slots, width)
        )

    query = query[..., :num_slots, :]
    key = per_slot(key, pad_sender)
    value = per_slot(value, pad_sender)
    if edge_key is not None:
        key = key + per_slot(edge_key, pad_edge)
        value = value + per_slot(edge_value, pad_edge)
    if edge_bias is not None:
        edge_bias = per_slot(edge_bias, pad_edge)  # (..., N0, W, H)
    query = _split_heads(query, num_heads).unsqueeze(-3)  # (..., N0, 1, H, dk)
    key, value = (_split_heads(t, num_heads) for t in (key, value))

    scores = _scores(query, key, edge_bias, scale)  # (..., N0, W, H)
    scores = scores.masked_fill(~pad_mask.unsqueeze(-1), float("-inf"))
    # Softmax over the slots, as in torch_geometric.utils.softmax. Rows
    # without edges are all -inf: shift them by 0 so that they give 0, not NaN
    seg_max = scores.detach().amax(dim=-2, keepdim=True)
    seg_max = seg_max.masked_fill(seg_max == float("-inf"), 0.0)
    exp = (scores - seg_max).exp()
    alpha = exp / (exp.sum(dim=-2, keepdim=True) + 1e-16)

    aggr = (alpha.to(value.dtype).unsqueeze(-1) * value).sum(dim=-3)
    aggr = aggr.flatten(-2)  # (..., N0, d)
    if num_slots < num_rec:
        aggr = F.pad(aggr, (0, 0, 0, num_rec - num_slots))
    return aggr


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
        k_ji = W_K h_j  (+ W_E  e_ji if edge_mode="key_value")
        v_ji = W_V h_j  (+ W_E' e_ji if edge_mode="key_value")
        s_ji = q_i . k_ji / sqrt(d_k)  (+ w_h . e_ji if edge_mode="bias")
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
        edge_mode="key_value",
        key_bias=False,
        value_bias=False,
        return_edges=False,
        backend="scatter",
        compile_aggregation=False,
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
        edge_mode: "key_value" adds projected edge features to keys and
            values. "bias" adds one scalar per head to the score only.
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
        compile_aggregation: wrap the aggregation in torch.compile (fuses
            the element-wise operations; same function)
        """
        super().__init__()
        if residual not in RESIDUAL_MODES:
            raise ValueError(f"Unknown residual mode: {residual}")
        if edge_mode not in EDGE_MODES:
            raise ValueError(f"Unknown edge mode: {edge_mode}")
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
        self.edge_mode = edge_mode
        self.backend = backend
        self.compile_aggregation = compile_aggregation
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
        if edge_mode == "key_value":
            self.k_edge = nn.Linear(edge_dim, out_dim, bias=False)
            self.v_edge = nn.Linear(edge_dim, out_dim, bias=False)
        else:
            self.edge_bias = nn.Linear(edge_dim, num_heads, bias=False)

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
        # parameter. (The score bias of edge_mode "bias" stays trainable, see
        # forward.)
        in_degree = torch.bincount(edge_index[1]) if has_edges else None
        self.single_edge = not has_edges or int(in_degree.max()) <= 1
        if self.single_edge:
            score_layers = [self.q_proj, self.k_proj]
            if edge_mode == "key_value":
                score_layers.append(self.k_edge)
            for layer in score_layers:
                layer.requires_grad_(False)
        elif backend != "scatter":
            self._register_index_tables(edge_index, backend)

    def _register_index_tables(self, edge_index, backend):
        """Fixed index tables of the csr and padded backends (not saved)."""
        sender, receiver = edge_index
        order = torch.argsort(receiver, stable=True)
        counts = torch.bincount(receiver, minlength=self.min_rec)

        def buffer(name, tensor):
            self.register_buffer(name, tensor, persistent=False)

        if backend == "csr":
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
        key_value_edges = self.edge_mode == "key_value"

        if self.single_edge:
            # Softmax over at most one edge is exactly 1: messages = values
            messages = self.v_proj(send_rep).index_select(-2, sender)
            if key_value_edges:
                messages = messages + self.v_edge(edge_rep)
            else:
                # The score bias cannot change the output. Keep it in the
                # autograd graph with an exactly zero gradient anyway, as in
                # the general case: otherwise edge_rep, and the edge embedder
                # that produces it, would get no gradient at all, which DDP
                # rejects. Costs one number per edge and head.
                messages = messages + (self.edge_bias(edge_rep) * 0).sum()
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

    def _aggregate(self, send_rep, rec_rep, edge_rep, num_rec):
        """
        a_i for every receiver: (..., num_rec, out_dim).

        Projects per node and per edge (the matrix products, the same for all
        backends), then runs the selected aggregation backend.
        """
        projections = (
            self.q_proj(rec_rep),
            self.k_proj(send_rep),
            self.v_proj(send_rep),
        )
        if self.edge_mode == "key_value":
            edge_terms = (self.k_edge(edge_rep), self.v_edge(edge_rep), None)
        else:
            edge_terms = (None, None, self.edge_bias(edge_rep))
        sizes = (num_rec, self.num_heads, self.scale)

        if self.backend == "scatter":
            function = _scatter_aggregate
            tables = tuple(self.edge_index)
        elif self.backend == "csr":
            function = _csr_aggregate
            tables = (
                self.csr_sender,
                self.csr_receiver,
                self.csr_perm,
                self.csr_counts,
            )
        else:
            function = _padded_aggregate
            tables = (self.pad_sender, self.pad_edge, self.pad_mask)
        function = _maybe_compiled(function, self.compile_aggregation)
        return function(*projections, *edge_terms, *tables, *sizes)
