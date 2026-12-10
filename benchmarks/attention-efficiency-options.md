# Sparse-attention efficiency options: overview for benchmarking

All options below are **off by default** and compute **the same function** as
the plain attention layer with the same parameters. Results differ only by
floating-point rounding.

Base configuration for all runs: `--attention_sites all --attention_heads 1`
(attention at every GraphEFM GNN site, `key_value` edges).

## Options

| Option | Flag | What it does | Expected effect | Restrictions |
|---|---|---|---|---|
| Single-edge fast path | always on | Sites where no node has more than one incoming edge (`decoder.down`, probably `m2g`): the softmax is exactly 1, so query, key and softmax are skipped | Faster and less memory at these sites (CPU: 1.5–2×), **bitwise identical** | none |
| CSR backend | `--attention_backend csr` | Edges sorted by receiver; softmax and sum as segment reductions instead of scatters with atomic additions | Benefit only measurable on GPU (no atomics) | none |
| Padded backend | `--attention_backend padded` | Incoming edges of each node in one padded row; softmax and sum dense, no scatter at all | Fast; best memory together with the options below | Memory overhead ≈ max/mean in-degree for per-edge tensors |
| **Triton backend** | `--attention_backend triton` | Fused GPU kernels, see below | Lowest memory (nothing per edge for backward), fewest memory passes | CUDA only; `sender_assoc` and `fold_value` only together with `edge_assoc` |
| torch.compile | `--attention_compile` | Compiles the aggregation (fuses element-wise operations) | CPU: 1.2–1.5× | torch 2.6 CPU fails in the backward of `scatter`/`csr` (PyTorch bug); GPU untested |
| Edge associativity | `--attention_edge_assoc` | `q·(W_E e) = (W_Eᵀq)·e` and `Σα W_E' e = W_E' Σα e`: edge projections per receiver instead of per edge | Much less per-edge compute | Alone: **more** activation memory; combine with `padded` or `triton` |
| Sender associativity | `--attention_sender_assoc` | The same for `W_K`, `W_V`: projects receivers instead of senders (e.g. `g2m`: 8.5k instead of 42k nodes) | Less compute at grid sites | **Only with 1–2 heads** |
| Value folding | `--attention_fold_value` | Folds `W_V`, `W_E'` into the node MLP's first layer (`W₁ₐ·W_V` formed from the parameters each forward pass) | Removes the V projection and the per-edge `W_E'` projection | **Only with 1–2 heads**; only at `receiver`-residual sites; alone **more** memory, use combined |
| Share latent-independent part | `--share_latent_independent` | GraphEFM: embeddings, prior and the decoder up to the last up layer depend only on Xᵗ⁻¹. Computed once for all samples with the same start state | CRPS stage, step 1: 3× → 1×; forecasting: all ensemble members at step 1 | Under gradient checkpointing (stages 3–4) it keeps the shared results: ≈ +14 % saved activations measured at d = 32 |
| Graph-embedding cache | `--cache_graph_embeddings` | Without gradients (validation, test, forecast) embed the static graph once instead of per step and member | Faster evaluation, **bitwise identical** | Never active in training; recomputed after every weight change |

## Suggested benchmark runs

1. Baseline: `--attention_sites all --attention_heads 1`
2. `+ --attention_backend padded --attention_edge_assoc --attention_sender_assoc --attention_fold_value`
3. `+ --attention_backend triton --attention_edge_assoc --attention_sender_assoc --attention_fold_value`
4. Run 2 or 3 `+ --share_latent_independent` (CRPS stage and forecasting)
5. Optionally `+ --attention_compile` (PyTorch backends only) and `--cache_graph_embeddings` for evaluation

## The Triton kernel (`neural_lam/triton_attention.py`)

**What it computes.** For every receiver i and head h, over its incoming
edges j → i:

```
s_ji = scale · (q_i · (k_j + E_ji) + r_i · e_ji)
α_ji = softmax over the edges into i      (+1e-16 in the denominator, as PyG)
out_i = Σ α_ji (v_j + F_ji),   eout_i = Σ α_ji e_ji
```

`E`/`F` (per-edge key/value terms, default mode) and `r`/`e` (back-projected
query and raw edge features, `edge_assoc`) are optional. Keys and values can
be shared across heads (stride 0, used for `sender_assoc` and `fold_value`).

**Forward kernel.** One program per receiver (and sample). It walks the
receiver's edges in CSR order in blocks of `BLOCK_E`, reads `k_j`, `v_j`, `E`,
`F`, `e` directly from the node and edge tensors, and keeps an online softmax:
running max `m`, running sum `l`, running weighted sums (the FlashAttention
trick). It writes only `out`, `eout` and `(m, l)` per receiver and head.
**No per-edge tensor is stored for backward**; with `edge_assoc`, per-edge
memory is reduced to the edge embedding that exists anyway.

**Backward kernel.** It recomputes `α` from `(m, l)` and uses
`δ_i = out_i·dout_i (+ eout_i·deout_i)` for the softmax gradient
`ds = α (dα − δ)`. Receiver and per-edge gradients are written directly.
Sender gradients (`dk`, `dv`) and `de` (shared across heads) are summed with
`tl.atomic_add`, like `index_add` in the original. Results are therefore not
bitwise reproducible across runs on the GPU, which is also true of the
original.

**Numerics.** Loads are converted to float32 and accumulation is in float32.
Outputs are returned in the input dtype (bf16 under autocast).

**Things to watch on the GPU**

- **Compilation:** `NUM_BLOCKS = ceil(max in-degree / BLOCK_E)` is a
  compile-time constant, so there is one compiled kernel per distinct value,
  i.e. a few per model. The first step is slower.
- **Block sizes are not tuned.** `BLOCK_E = min(16, 4096 / width)`. At d = 1024
  a program holds wide tiles, and register pressure may limit occupancy.
  Autotuning is the next step if it is slow.
- **Atomic contention:** senders with many outgoing edges (e.g. mesh nodes in
  `m2g`) receive many atomic additions in backward.
- **Not yet run on a GPU.** Correctness is verified in Triton's interpreter
  mode (`TRITON_INTERPRET=1`) with Triton 3.2 and 3.3, Python 3.9 and
  torch 2.6 (the Piora versions). The tests in
  `tests/test_triton_attention.py` check it against a PyTorch reference and
  the default layer, to ≤ 1.4e-6 in float32 for every mode, 1–3 heads,
  receivers without edges and duplicate edges.
