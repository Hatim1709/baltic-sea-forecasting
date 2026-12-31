# Experimental N-rank GraphEFM training

This path runs the existing `GraphEFM.training_step` on real configured data
with a configurable number of cooperating processes. It includes the encoder,
sampled latent representation, decoder, likelihood, optional learned prior
and KL term, backward pass and AdamW update. It does not use Lightning DDP or
divide different examples between processes.

## Scope of the boundary bridge

Each interaction layer computes receiver-owned node/edge rows and exchanges
the remote sender features it needs. Its outputs are differentiably assembled
in global order before the next existing model operation. The same parameters
are shared by all ranks. One explicit SUM reduction combines their parameter
gradients after backpropagation.

**Full node/edge representations at layer boundaries and the original
embedders remain replicated.** This is an integration bridge, not persistent
sharding of every model tensor. Memory reductions and useful maximum widths
must be measured; a successful run alone is not a speedup or capacity claim.

The initial runner accepts one training forecast step, float32, AdamW,
and checkpointing disabled; the CRPS term of the objective needs the
owner-valid or sharded mode. It supports the common global
configuration where the input and output grid have the same node namespace.
Separate atmospheric/boundary input grids, checkpoint restoration,
plotting and other precision/optimizer modes are rejected or outside this
entry point. Validation is available in the owner-valid and sharded modes
(`--gp-val-batches`). Existing `neural_lam.train_model` behavior is unchanged.

## Prepare owners for the same graph used by the model

For a first integration smoke run, prepare a deterministic geometric baseline
using the existing PyTorch environment. Generated owners and results belong
outside the source checkout. From the repository:

```bash
python neural_lam/partition_owners.py \
  --graph-dir /data/sample_data/graphs/global_hierarchical_graph \
  --geometric \
  --output-dir /runs/full-graph
```

An existing fine-mesh ownership vector can be supplied with `--mesh0-owner`
instead of `--geometric`. The preparation
records the graph fingerprint and separate owners for grid and mesh levels.
The training command validates the owners against its actual graph files.
For example, replace `--geometric` with
`--mesh0-owner /runs/selected-mesh-partition/mesh0_owner.pt` to reuse an exact
previous candidate.
Known metadata formats have their original graph guards checked on import.
A bare owner tensor contains no original graph identity; its lineage remains
recorded as unverified, while the newly prepared complete plan is fingerprinted
against the current graph.

Alternatively, compute a new METIS partition in a preparation environment
with Python 3.10 or newer, PyTorch and PyMetis:

```bash
python -m pip install "pymetis==2025.2.2"
python neural_lam/partition_owners.py \
  --graph-dir /data/sample_data/graphs/global_hierarchical_graph \
  --metis-seed 9 \
  --output-dir /runs/full-graph-metis9
```

A seed alone does not guarantee identical partitions across METIS builds or
architectures; record the build and preserve owner vectors when comparing
machines. **The training runner does not import or require PyMetis.**

Copy `owners.pt` to the run directory on the training machine, preserving the
same downloaded graph files. This avoids rebuilding METIS partitions in the
training environment. The full model dependencies are needed for training,
whereas the standalone preparation script only needs PyTorch and, when
computing a new METIS fine-mesh partition, PyMetis.

## First run on two GPUs

Use the same configuration and graph that were used for owner preparation:

```bash
torchrun --standalone --nproc-per-node=2 \
  -m neural_lam.train_graph_parallel \
  --config_path /data/sample_data/global_ocean_1.yaml \
  --graph global_hierarchical_graph \
  --partition-dir /runs/full-graph \
  --gp-output-dir /runs/two-gpu-first-step \
  --gp-device cuda
```

The defaults are a batch of one, one optimizer step and widths 16/8/8/4 for
the main/grid/fine-mesh/edge representations. Every rank checks that its
arguments, configuration, ownership arrays, initial parameters and actual
batch values agree. There is no DistributedSampler. Model RNG states are
synchronized, so full-shaped latent sampling is shared between graph ranks.
The receiver-owned wrappers must not consume random numbers. Standard MLP
MC-dropout must remain disabled for this mode.

## Choose another process/GPU count

Set `torchrun --nproc-per-node=K` and supply an owner artifact with exactly
`partition_count=K`. One process uses one visible CUDA device. Owner schema 2
remains the historical two-partition format; schema 3 accepts a positive
partition count, including one. The loader checks the graph fingerprint,
namespaces, integer labels and agreement with the actual process group.
The legacy preparation CLI above still generates two-way plans. Use the
separate N-way producer to generate plans for other counts; changing the
launch count does not repartition an existing artifact.

Each relation now has sorted send/receive sender IDs and local indices per
peer, matching schedule contract v1. The runtime derives these schedules
from the checked graph and owner arrays, without importing a partitioner.
It posts all nonempty peer operations in one batch. Backward returns each
peer's halo derivatives and adds contributions when a sender is used by
multiple peers. Empty local relations and ranks with no peers participate
in the global collectives. A collective during layer installation initializes
the communicator before the first sparse NCCL point-to-point batch.

The global tensor interface and replicated embeddings remain unchanged.
Supporting N processes does not establish strong scaling, a larger feasible
model, mixed precision, checkpointing or sparse-attention integration.

The focused gate runs actual InteractionNet, PropagationNet and FlexibleNet
operators with sum/mean aggregation, duplicate edges, unequal ownership,
one-way traffic and empty local work. It also executes the original
hierarchical GraphEFM equations, including the encoder, learned prior,
decoder, two forecast steps and two AdamW updates, in a no-I/O fixture.
Outputs, losses, input and parameter derivatives, updated parameters and
optimizer state are compared to the serial reference in float64 with
`rtol=2e-8, atol=2e-9`. The fixture's two-step test does not extend the
production runner's one-step restriction.

```bash
# Real CPU/Gloo; one, two, three and four separate processes.
python -m pytest --noconftest tests/test_graph_parallel_nway.py -q

# Same gates on an allocation with four visible CUDA devices.
NJORD_NWAY_BACKEND=nccl NJORD_NWAY_COUNTS=1,2,3,4 \
  python -m pytest --noconftest tests/test_graph_parallel_nway.py -q
```

In a socket-restricted environment, explicitly set
`NJORD_TEST_BACKEND=filetest` for the CPU gate. That substitutes a test-only
FileStore transport; a pass is numerical/process-level evidence, not a
Gloo/NCCL or GPU performance result. GPU runs remain a separate gate.

Before the first distributed step, each rank executes a disposable serial
reference from identical weights, batch and RNG state. It then restores the
RNG and runs the partitioned step. The check compares loss, predicted means
and standard deviations, every parameter gradient and one AdamW parameter
update. The serial reference is released before recording the distributed
step's GPU peaks. This check temporarily requires enough memory for a serial
reference as well as the original model; start with the small defaults.

Loss, predictions and updated parameters use pointwise `assert_close` with
`rtol=1e-4`, `atol=1e-5`. Partitioning changes the summation order of shared
parameter gradients, and cancellation can affect individual small entries.
Each gradient tensor instead has to satisfy **both** bounds, with `n` entries:

```text
L2(g - reference) <= atol * sqrt(n) + rtol * L2(reference)
max(abs(g - reference)) <= atol + rtol * max(abs(reference))
```

Gradient shapes, dtypes, finite values and unused (`None`) status must also
agree. The report retains per-tensor absolute errors, relative L2 errors,
scaled bounds and pointwise mismatch counts. CUDA correctness runs disable
TF32. These checks do not imply bitwise identity of float32 reductions.

The distributed loss is divided by the process-group size before backward. Differentiable
boundary assembly accumulates replica derivative contributions, while
`sum_parameter_gradients` combines all local contributions exactly once.
Do not wrap this runner in DDP or add another gradient averaging mechanism.

CPU/Gloo can exercise the same entry point when the real data dependencies
and configured dataset are available:

```bash
torchrun --standalone --nproc-per-node=2 \
  -m neural_lam.train_graph_parallel \
  --config_path /data/sample_data/global_ocean_1.yaml \
  --graph global_hierarchical_graph \
  --partition-dir /runs/full-graph \
  --gp-output-dir /runs/two-cpu-first-step \
  --gp-device cpu
```

## Owner-valid and sharded modes: no assembly collectives

`install_graph_parallel(model, owners, mode=...)` selects one of three modes.
`"assembled"` (default) is the bridge described above: it all-reduces every
layer output, and its gradient, onto every rank. `"owner_valid"` and
`"sharded"` issue no collective inside the training step. They rest on three
properties of the GraphEFM objective:

1. A wrapped layer reads only the sender, receiver and edge rows its rank
   owns. Remote sender rows arrive through the halo exchange from their
   owner. Rows a rank does not own are never read.
2. Every operation between two wrapped layers (embedders, projections,
   residual additions, the latent parameter map, sampling, clamping) maps row
   `i` of its input to row `i` of its output.
3. The objective combines rows in two places only: the likelihood sum over
   grid nodes, weighted by `loss_mask`, and the KL sum over the latent mesh
   level.

In **owner-valid** mode tensors keep their global shape, but on rank `r`
only owned rows are meaningful. A layer scatters its owned output rows into
zeros locally. `mask_owned_reductions` multiplies `loss_mask` by grid
ownership and the KL entries by ownership of the latent mesh level, so rank
`r` computes

```text
L_r = sum over owned grid rows of the likelihood terms
      + beta * sum over owned latent rows of the KL terms,     sum_r L_r = L
```

Each rank calls `backward()` on its own `L_r`, **not** on `L_r / world_size`.
Derivatives with respect to remote rows flow back through the halo exchange,
and `sum_parameter_gradients` adds the per-rank parameter gradients:
`sum_r dL_r/dtheta = dL/dtheta`. The shared model RNG state is still
required, so that the full-shaped latent sample agrees on owned rows.

In **sharded** mode a rank stores only the rows it owns, in increasing
global order. `shard_model_state` slices the grid static features, the loss
mask, the mesh static features and the static edge features once (an edge
belongs to the owner of its receiver). Layers take and return owned rows
directly, and `shard_batch(model, batch)` slices each batch. All work between
layers and all stored activations then shrink with the partition, not only
the layer work. The objective is the same `L_r` without any mask. One detail
needs care: the latent sample. The serial model draws noise for all latent
nodes at once, so GraphEFM draws that full noise tensor from the shared RNG
state and keeps its own rows (`latent_noise_rows`).

```python
install_graph_parallel(model, owners, mode="sharded")
optimizer = model.configure_optimizers()["optimizer"]
for batch in loader:                      # same batch on every rank
    batch = shard_batch(model, move_to_device(batch))
    sync_rng()                            # same RNG state on every rank
    optimizer.zero_grad(set_to_none=True)
    loss = model.training_step(batch)     # L_r
    loss.backward()                       # not loss / world_size
    sum_parameter_gradients(model)
    optimizer.step()
    logged = sum_over_ranks(loss)         # L, outside the hot path
```

Limits of both modes:

- The ELBO and the CRPS term (`--crps_weight`) are covered; the
  data-parallel CRPS of `--train_distr_crps` is not.
- Validation runs through `validation_step` (next section). Plots and saved
  forecasts need fields of the whole grid: gather them explicitly with
  `gather_owned`.
- The loss on one rank is a partial sum. Use `sum_over_ranks` for logging.
- Rows a rank does not own hold finite but meaningless values. Any new
  operation that mixes rows outside a wrapped layer breaks property 2 and
  must be gathered or masked first.
- In owner-valid mode, row-local work between layers is still executed for
  all rows on every rank; only layer work is divided. Sharded mode divides
  both.
- Sharded mode additionally rejects separate boundary and atmosphere node
  sets (`boundary_forced`, `use_atmosphere_g2m`) and sampled observation
  noise, and requires the hierarchical graph. Atmosphere forcing that is
  concatenated to the grid features is supported. Its sliced
  buffers make `state_dict()` rank-specific; parameters are unaffected.
- Every rank still loads the full batch and holds all parameters.

`sum_parameter_gradients` reduces all gradients in flattened buckets (one
flag collective, then one collective per 64 MiB) in both modes;
`bucket_bytes=0` selects the earlier per-tensor reduction. Afterwards each
`parameter.grad` is a view into its reduced bucket.

The transport of the parameter gradients is bound by the link between
the GPUs and does not shrink with the partition (one float32 copy of all
parameters; on Piora's PCIe-only A100 nodes 11 to 15 GB/s). Starting each
bucket's all-reduce during backward, as soon as its gradients were final,
gave the same sums but slower updates on those nodes (commits `ca0d9f0` and
`e95655c`, reverted): backward slowed down by more than the transport time
that was moved into it.

Two settings outside the runtime change the time of an update without
changing its gradients:

- `CUBLAS_WORKSPACE_CONFIG=:4096:8` adds about 80 microseconds of host time
  to every GPU matrix product (97 instead of 15 microseconds per call on an
  A100 with torch 2.6.0+cu124, independent of the matrix size). PyTorch
  needs the variable only under `torch.use_deterministic_algorithms(True)`.
  The runner no longer sets it.
- Gradient checkpointing of the autoregressive steps computes each step's
  forward a second time inside backward. A sharded rank stores a fraction of
  the activations, so checkpointing can be switched off where the full model
  on one GPU needs it.

The runner selects the mode with `--gp-mode assembled|owner_valid|sharded`
(default `assembled`); its first-step check then compares the summed loss,
gathered predictions and reduced gradients with the serial reference.

The gate `tests/test_graph_parallel_owner_valid.py` compares both modes with
the serial layers and the serial GraphEFM objective in float64
(`rtol=2e-8, atol=2e-9`) for one to four ranks. In owner-valid mode, layer
inputs carry NaN in every row the rank does not own, so a read of a
non-owned row fails. It checks gathered outputs, the summed partial loss, input and parameter
gradients, AdamW state after repeated updates, the real non-reentrant
autoregressive checkpoint, and that forward and backward issue zero
collectives.

```bash
python -m pytest --noconftest tests/test_graph_parallel_owner_valid.py -q
NJORD_NWAY_BACKEND=nccl NJORD_NWAY_COUNTS=1,2,3   python -m pytest --noconftest tests/test_graph_parallel_owner_valid.py -q
```

### Sparse attention layers (`--attention_sites`)

The attention layers of `--attention_sites` (`BipartiteEdgeAttention`) run in
all three modes through the same adapter as the original layers. No new
communication is needed:

- The new row of receiver `i` is `h_i' = h_i + MLP([h_i, a_i])` (or
  `a_i + MLP(...)`), with `a_i = sum_j alpha_ji v_ji` and `alpha_ji` the
  softmax over the edges into `i`. Every edge lives on the rank that owns its
  receiver, so the softmax and the sum of one receiver are complete on that
  rank.
- Remote senders arrive through the halo exchange, as rows of width
  `send_dim`. Keys and values are projected after the exchange, on the
  receiving rank; the exchanged bytes per layer are the same as for the
  original layer at that site.
- The layer does not update edge representations. Where it returns them
  (same-level sites), the adapter hands back the tensor it was given. In the
  assembled mode this saves the all-reduce of the edge rows; in owner-valid
  mode the rows of other ranks keep their input value instead of zero, which
  the mode allows (only owned rows are defined).
- `--ckpt_policy` reaches the attention layers (`internal` and its nested
  forms checkpoint the node update of each layer), the halo cache replays
  their halos, and `--compile_layers` compiles their node update. torch 2.6
  compiles this layer for GPUs only; on a CPU its code generation stops
  with an assertion.

Before this, a model with attention sites was not usable in graph-parallel
mode: attention layers were left without an adapter. With attention at some
sites, the assembled mode computed them on every rank in full, the sharded
mode stopped with `edge_index has an index outside the given nodes`, and the
owner-valid mode ran and returned a wrong objective without an error (0.7 %
off in the test fixture, two ranks). With attention at all sites the install
stopped with `No supported graph layers found`.

A layer class that carries an edge list but has no adapter now stops the
install before the model is changed. This applies to
`--decoder_intra_layer attention` (`StaticEdgeAttention`); use
`--attention_sites decoder.intra` instead.

Gate (float64, 1 to 4 ranks, `rtol=2e-8, atol=2e-9`, the checks of the two
gates above with attention layers):

```bash
python -m pytest --noconftest tests/test_graph_parallel_attention.py -q

NJORD_NWAY_BACKEND=nccl NJORD_NWAY_COUNTS=1,2,3,4 \
  python -m pytest --noconftest tests/test_graph_parallel_attention.py -q
```

It covers single layers (both residual forms, both edge modes, with and
without returned edges, open and fixed receiver count, duplicate edges, a
receiver without edges, an empty edge set, a rank that only sends) and
GraphEFM with attention at the same-level sites, at all sites, and at all
sites with `--attention_edge_mode bias`: module outputs, the objective, input
and parameter gradients, parameters and AdamW state after two updates;
without checkpointing and with `unroll`, `internal`, `unroll+internal`,
`selective`, `latent` and `latent+internal`, with and without the halo cache.

Passed on CPU with Gloo (1 to 4 ranks) and on two A100 with NCCL (1 and 2
ranks, Piora job 121453).

Training command on two A100 (jobs 121453 and 121454; 1 degree sample data,
small widths, six updates, the graph on 2 GPUs against 1 GPU, relative L2
difference of all weights):

| Precision, options | Attention at same-level sites | Attention at all sites | Original layers |
| --- | --- | --- | --- |
| float64 | 2.8e-17 | 8.0e-17 | 1.9e-17 |
| float64, `--ckpt_policy internal` | 2.8e-17 | 8.0e-17 | not run |
| float32 | 1.7e-4 | 2.5e-4 | 2.4e-4 |
| float32, `internal`, `--compile_layers` | 1.7e-4 | 2.4e-4 | 2.4e-4 |
| float32, two forecast steps, `latent+internal` | 1.5e-4 | 1.8e-4 | 2.5e-4 |

The float32 differences are rounding (different summation order on 1 and 2
GPUs, amplified over six updates at learning rate 1e-3); the original layers
show the same size. The last two rows could not be run in float64: nested
checkpoints and compiled layers stop in backward under `--precision 64`,
with the original layers as well, because Lightning sets the default data
type to float64 only during the forward pass.

Not measured: the reference widths, 0.25 degree, more than two GPUs with
NCCL, update time and memory.

### Validation in both modes

`validation_step(model, batch, batch_idx)` runs the model's own
`validation_step` on the rows of each rank and returns the logged values of
the whole grid. Two things differ from training:

1. **The forecast samples the latent from the prior** (`predict_step`), in
   the deterministic forecast and in every ensemble member. GraphEFM draws
   all latent samples through `sample_latent`, which in sharded mode draws
   the noise of all latent nodes from the RNG state shared by the ranks and
   keeps the rows of the rank. All ranks must enter with the same RNG state.
2. **Every validation quantity is a mean over the grid**,
   `sum_i m_i v_i / sum_i m_i` per variable with the loss mask `m`, followed
   by operations that are linear in it (sum over variables, mean over batch
   and forecast steps). A rank sums over its own rows and divides by the
   mask sum of the whole grid (`metrics.grid_mask_total`, buffer
   `loss_mask_total`). The values of the ranks then add up to the serial
   value; one all-reduce per validation batch forms the sum.

Afterwards the new entries of `model.val_metrics` hold the values of the
whole grid on every rank; `validation_summary(model)` averages them over
the batches. Quantities that are not linear in the grid mean (RMSE,
spread/skill ratio) are computed from these, as in the serial model. The
same holds for inference: it uses the same forecast and the same means, and
additionally needs the predicted fields, which `gather_owned` assembles.

Not covered: sampled observation noise and example plots (both rejected).

The CRPS term of the training objective is such a grid mean as well
(two trajectories sampled from the prior, almost fair CRPS, masked mean).
Installation wraps `training_step` so that it divides by the mask sum of
the whole grid; the term on one rank is then that rank's part, and
`sum_r L_r = L` holds for the whole objective. A grid mean must not sit
inside a function that gradient checkpointing recomputes during backward,
because backward runs outside `training_step`; none does today.

The runner evaluates `--gp-val-batches N` validation batches before
training and compares every logged value and metric with the serial
validation step. The gate `tests/test_graph_parallel_validation.py` does the
same in float64 for one to four ranks, with a loss mask of unequal weights,
and additionally checks the RNG state after the step, one all-reduce per
step, and that per-rank means without the mask sum of the whole grid fail
the comparison. It also compares the objective with the CRPS term: summed
loss, input and parameter gradients and AdamW state, with and without the
autoregressive checkpoint.

```bash
python -m pytest --noconftest tests/test_graph_parallel_validation.py -q
```

### Several instances in one launch

An instance is what one GPU was before: it holds one batch and computes the
whole objective of that batch, with the graph split over its `x` ranks. A
launch of `G * x` ranks holds `G` instances and therefore `G` batches, the
batch parallelism of ordinary data-parallel training.

```python
layout = create_instances(x)  # rank r -> instance r // x
install_graph_parallel(model, owners, group=layout.group, mode="sharded")
loss = model.training_step(shard_batch(model, batch))  # this instance's batch
loss.backward()
reduce_instance_gradients(model, layout)
```

Rank `r` of instance `g` holds the partial derivative `d_gr`. The gradient
of the mean objective over the `G` batches is `(1/G) sum_g sum_r d_gr`: one
sum over all ranks of the launch, divided by `G`. Halo exchange and the
validation reduction stay within the instance (`group=layout.group`). The
ranks of an instance need the same batch and the same random seed, other
instances another batch and another seed. With `x = 1` this is plain
data-parallel training.

`tests/test_graph_parallel_instances.py` checks layouts `G x X` of 1x2, 2x1,
2x2, 3x2 and 2x3 against one serial model that processes the `G` batches one
after the other: mean objective, gradients, two AdamW updates, validation
values and consumed random numbers, in both modes with and without
checkpointing. Run on CPU/Gloo in float64.

### Training with `train_model`

```bash
python -m neural_lam.train_model ... --model graph_efm     --graph_parallel_gpus 2 --graph_parallel_plan plans/n2
```

`--graph_parallel_gpus x` trains every batch on one instance of `x` GPUs.
The number of GPUs of the launch is chosen as before; it must be a multiple
of `x`, and the launch then holds that many instances, each with its own
batch. `--graph_parallel_plan` names the owner plan with `x` parts
(`n1` for `x = 1`), `--graph_parallel_mode` the runtime mode (default
`sharded`). Epochs, schedulers, phases, logging, validation and checkpoint
callbacks are those of `train_model`.

What changes underneath (`neural_lam/graph_parallel_training.py`):

- `InstanceStrategy` is the `ddp` launch without `DistributedDataParallel`.
  The `GraphParallelInstances` callback installs the runtime when fitting
  starts (after a checkpoint was loaded) and calls
  `reduce_instance_gradients` after every backward pass, before gradient
  clipping.
- The ranks of an instance load the same sample (the paired sampler with
  pair size `x`, for training and validation) and are seeded alike at every
  epoch start.
- Logged training values are scaled by `x`, so that the mean over all
  ranks, which `sync_dist=True` forms, is the mean over instances.
  Validation values are reduced within the instance first.
- Saved checkpoints have the format of the serial model
  (`keep_serial_state_format`): the install renames layer weights and the
  sharded mode stores one rank's rows of some buffers, which a checkpoint
  must not contain. A run can change `x`, or continue with the ordinary
  serial command, at any saved epoch.

Not supported: `--eval`, example plots (`--n_example_pred 0` is required),
`--train_distr_crps`, dropout, `accumulate_grad_batches` other than 1. Every
rank of an instance loads the whole sample from disk.

Checked with the real model and data in job 102111 (piora6, four V100, 1
degree graph, default small widths, FP32, 12 updates in 2 epochs with
validation): the saved weights of 1, 2 and 4 GPUs per instance agree to a
relative L2 difference of 1.2e-8, those of two instances of 1 and of 2 GPUs
to 1.0e-8 (control with other batches: 3.3e-3); the best validation loss
agrees to 7 digits. A 2-GPU checkpoint continued in the ordinary serial
command, a 1-GPU checkpoint on 4 GPUs and a 4-GPU checkpoint on 1 GPU (the
last two agree to 1.9e-8). One run with BF16, two forecast steps and the
CRPS term on 2 x 2 GPUs completed. Not checked: the multi-phase schedulers,
more than one node, the 0.25 degree data, a full training run.

### AdamW state split over the launch (`--optimizer_sharding zero1`)

Every rank of a launch holds the same weights, gradients and AdamW moments:
16 bytes per parameter, which more GPUs do not reduce. `--optimizer_sharding
zero1` (ZeRO stage 1, `neural_lam/sharded_adamw.py`) keeps 1/N of the two
moments on each of the N GPUs: 8 + 8/N bytes per parameter instead of 16.

`ShardedAdamW` replaces the gradient all-reduce by its two halves. The
parameters are packed into flat buckets of 64 MiB, as in
`sum_parameter_gradients`, and each bucket is padded to a multiple of N. A
reduce-scatter gives rank r the summed gradient of the r-th slice of every
bucket (times `1/G` for G instances). Rank r runs AdamW on that slice, then
an all-gather gives every rank the updated weights. The bytes sent equal
those of today's all-reduce. The slice may cut a tensor anywhere, which is
exact for AdamW because its update is elementwise. The update calls the
function `torch.optim.AdamW.step` calls (`torch.optim.adamw.adamw`), so each
element sees the same arithmetic.

- `GraphParallelInstances` sets the scale `1/G` and no longer sums the
  gradients itself. After the step no rank holds a gradient
  (`parameter.grad` is `None`).
- `--grad_clip` is applied by the optimizer to the summed gradient, with the
  norm formed by one scalar all-reduce; the trainer's clipping is off. With
  replicated AdamW Lightning clips after `reduce_instance_gradients`. With
  sharding it would clip each rank's unreduced gradient, so it is rejected.
- Checkpoints have the format of `torch.optim.AdamW`, whatever N is.
  Lightning calls `consolidate_state_dict` on every rank before saving and
  writes the state that rank 0 collected. A checkpoint written with N GPUs
  loads with any other number of GPUs, and with or without sharding.
- Only `--optimizer adamw` and only with `--graph_parallel_gpus`: Muon and
  SOAP act on whole matrices, and under `ddp` DistributedDataParallel
  would already have averaged the gradients. `train_graph_parallel` rejects
  the option because it sums the gradients itself.

Checked on the CPU with Gloo in float64 (`tests/test_sharded_adamw.py`):

- On 1 and 2 ranks the weights and the gathered state after three updates
  are bit-identical to the replicated AdamW of the summed gradient. On 3 and
  4 ranks they agree to rounding, because the reduce-scatter may add in
  another order. The checks use two param groups, small buckets that cut
  tensors, and parameters without a gradient on some or all ranks.
- Clipping matches `clip_grad_norm_`.
- Checkpoints written on 2, 3 and 4 ranks continue on 1, 2, 3 and 4.
- Under Lightning, with two spawned ranks, two epochs and a resume from
  either kind of checkpoint, the weights, the optimizer state and the
  learning-rate schedule are bit-identical to the replicated run.

Checked on Piora (A100 80 GB, jobs 103982, 103983, 103986; record in the
project repository, `experiments/results/2026-12-12-zero1-piora`):

- The same tests with `NJORD_TEST_BACKEND=nccl` on 1 to 4 GPUs.
- `train_model` at 0.25 degree, the authors' model from their weights,
  float64, 4 updates on 4 GPUs: weights and optimizer state agree with the
  replicated AdamW to 2e-14 of the update, also with `--grad_clip`.
  Resumed on 2 GPUs, from a zero1 or a replicated checkpoint, the next
  updates agree too (bit-identical from the replicated one).
- Memory at width 2048 in BF16 on 4 GPUs (the capacity launch of the
  benchmark runner, variant `sh4-z1`): peak 66.5 GiB instead of 71.8 GiB,
  the AdamW state 1.76 GiB instead of 7.04 GiB per GPU, update time
  unchanged.

Not checked: several nodes, several instances on GPUs, BF16 through
`train_model`, a long run.

### Garbage collections during training (diagnosis)

In the benchmark of the sharded mode every rank ran a full collection of the
Python garbage collector about every ten updates, about 250 ms each, inside
the update; the other ranks of the instance wait for it (project findings
log F-046). Whether the training command does the same is measured with

```bash
python -m neural_lam.train_model ... --garbage_collection log
```

which writes `saved_models/<run>/garbage-collection-rank<r>.json`: per
update its wall time and the collections that began inside it, and a
summary (full collections, their mean duration, their share of the update
time). `freeze` records the same after `gc.freeze()` at the start of
fitting, `off` with the collector switched off while fitting. The three
modes synchronise the GPU around every update. The default changes
nothing. `tests/test_collection_log.py` checks the record.

First run (Piora job 102823, 1 degree reference workload at width 1024, 60
updates): on 4 GPUs in sharded mode every rank ran a full collection of
315 to 380 ms every 17 to 21 updates, and 8 of 60 updates carried one
(about 4 % of the mean update); on one GPU 3 collections of about 195 ms
(0.4 %). With `freeze` a full collection took 3 to 5 ms. A gain in the mean
update was not resolved by one run per mode, and the `off` run was
disturbed for 30 updates and shows nothing either way.

### Deterministic mode and the duration of an update

`train_model` builds its trainer with `deterministic=True`, as the upstream
code does. PyTorch then replaces the sums over graph edges (`scatter_add_`)
and the gradients of row selections (`index_add_`) on the GPU by a sorted
accumulation. `--deterministic off` uses the default algorithms; `on`
remains the default.

Measured with the benchmark runner, not with `train_model` (Piora job
103524, 1 degree reference workload, hidden width 1024, BF16, A100):

| | `on` | `off` |
| --- | --- | --- |
| 1 GPU | 2420 ms | 606 ms |
| 4 GPUs, sharded | 948 ms | 370 ms |

`train_model` with the mode on took 2431 ms and about 1100 ms for the same
workload (job 102823). The first update in FP32 agrees to 1e-7 relative
between the two modes. `on` gives identical numbers only for a repeat with
the same seed on the same number of GPUs; a different partition changes
the order of the sums in either mode. State the mode with every timing: a
speed-up against a single-GPU run with the mode on is larger (2.55 on 4
GPUs) than against one with the mode off (1.64).

`train_model` in both modes (job 103563, same workload, `--num_workers 1`,
time from batch start to batch end): one GPU 616 ms with `off` and 2431 ms
with `on`; 4 GPUs sharded 935 ms with `on`. With `off` on 4 GPUs the
update itself takes 365 ms, as in the benchmark, but the loop completes
one only about every 620 ms: three ranks wait for the fourth to start the
next update. The cause is the data loader, see the next section.

### Precision of float32 matrix products (`--matmul_precision`)

`train_model` sets `torch.set_float32_matmul_precision("high")`, as the
upstream code does. On GPUs with TF32 (A100) float32 matrix products then
keep about 3 decimal digits; a V100 has no TF32 and computes them in full
float32. A run on 4 GPUs multiplies matrices of other shapes than a run on
one GPU, so with TF32 the two differ from the first update:

| 1 degree graph, 12 updates, 1 against 4 GPUs | Saved weights (relative L2) |
| --- | --- |
| piora6, V100 (job 102111) | 1.2e-8 |
| piora1, A100, `high` (jobs 103798, 103799, 103800) | 2.9e-4 |
| piora1, A100, `highest` (job 103800) | 1.4e-8 |

This is not an error of the graph-parallel modes: three versions of the
code give the same weights bit for bit on the same node, and float64 runs
agree to 3e-14 of the update. `--matmul_precision highest` computes the
products in full float32 on every GPU; with it the A100 runs give the
losses of the V100 runs digit for digit. Use it, or `--precision 64`, for
equality checks through `train_model`; `train_graph_parallel.py` and the
benchmark runner always use `highest`. With the collection log on, the
setting is recorded per rank as `float32_matmul_precision`.

### Data loading has to keep up with the update

Every rank loads its own batch, and an update begins when the last rank of
the instance has its batch. A rank that still waits for data begins late,
and its peers wait for it inside the update, at the first exchange. The
record of `--garbage_collection log` shows this: every update carries
`start_unix`, `end_unix` and `since_previous_ms`, the time since the
previous update of the same rank ended.

On the 1 degree sample data loading one sample took 560 ms, so a loader
with one worker delivered a batch every 560 ms, against 365 ms for a
sharded update on 4 GPUs. Piora job 103586, same workload as above,
`--deterministic off`, median time from the end of one update to the end
of the next within an epoch:

| Workers per rank | 4 GPUs, sharded | One rank waits for its batch |
| --- | --- | --- |
| 1 | 602 to 695 ms | 230 to 280 ms per update |
| 2 | 399 ms | no (14 to 16 ms between updates on every rank) |
| 4 | 382 ms | no |
| 8 | 389 ms | no |

One GPU: 630 ms with 1 and with 4 workers. With deterministic mode on the
update is slower than the loader and nothing waits.

Half of the 560 ms was spent comparing coordinates: the standardisation
statistics were lazy (dask) arrays, and every sample subtracts and divides
by them. `WeatherDataset` now computes them once. The samples are the same
byte for byte (60 tensors of the 10 training samples, job 103603), and a
sample loads in 270 ms. After the change (job 103605):

| Workers per rank | 4 GPUs, sharded | 1 GPU |
| --- | --- | --- |
| 1 | 381 ms | 630 ms |
| 2 | 376 ms | |
| 4 | 377 ms | 629 ms |

That is a speed-up of 1.67 from one to four GPUs in the training command,
against 1.70 for the update alone in the benchmark (606 and 357 ms). What
remains between two updates is 12 to 15 ms per rank.

What to keep in mind:

- The workers of all ranks together must deliver more batches per second
  than the instance computes. Leave `--num_workers` at its default of 4
  unless the node is short of CPU cores; the jobs above that waited had set
  it to 1. Loading time grows with the grid and the update time falls with
  the number of GPUs.
- A second change removes the comparison of coordinates when the forcing
  windows of a sample are joined (`WeatherDataset._concat_steps`): the
  windows are slices of one array, and `xr.concat` otherwise builds the
  tuple of every grid node to compare the grid's multi-index. Samples and
  windows, coordinates included, are identical (Piora job 103793, CPU
  only). Loading one sample, median:

  | | As upstream | Statistics once | and windows joined directly |
  | --- | --- | --- | --- |
  | 1 degree (29 MB per sample) | 560 ms | 274 ms | 130 ms |
  | 0.25 degree (465 MB per sample) | 4.1 s | 3.1 s | 1.7 s |

- At 0.25 degree (675 219 grid nodes) one worker now delivers a batch
  every 1.9 s, 2 workers every 0.9 s and 4 workers every 0.36 s (job
  103792; before both changes 4.4, 2.1 and about 0.8 s). The benchmark's
  update takes 2346 ms on one GPU and 903 ms on 4 at hidden width 512,
  and 412 to 620 ms on 4 GPUs at width 256. The default of 4 workers per
  rank covers these; with one or two workers the 4-GPU runs would wait.
  No training run was made at 0.25 degree: check `since_previous_ms` in
  the first one. What remains of the 1.7 s is the standardisation
  arithmetic on 465 MB (about 0.8 s) and reading (about 0.5 s).
- At the start of every epoch the loader begins anew, and the first batch
  arrives after about one loading time (480 ms; 720 to 820 ms before the
  change). The ranks receive it at different times, so the first update of
  an epoch takes 450 to 600 ms on 4 GPUs. With epochs of 5 or 10 updates,
  as in these checks, that is visible in the mean; in a real epoch it is
  not.
- Worker processes start one after the other, about 5 s each, once per
  run.
- Every rank draws its own run number, so the records of the ranks lie in
  different folders under `saved_models/`.

## Results and subsequent experiments

The runner prints per-rank loss, step time and CUDA allocated/reserved peaks
and writes `graph_parallel_run.json` in the requested output directory. It
records the implementation revision, working-tree status, source hashes,
arguments, relation installation counts
and first-step equivalence status. The values are smoke-run records, not a
warmed-up repeated benchmark.

After the first small correctness run passes, `--gp-max-steps` controls the
number of optimizer steps; `--epochs` remains an upper epoch bound. The
usual width arguments can be changed deliberately. For capacity experiments
whose serial counterpart does not fit, `--gp-skip-first-step-check` explicitly
skips that reference and records the omission. Such a run does not supply new
equivalence evidence. Keep the passed small-run configuration and results.

The distributed-layer tests separately compare node/edge input gradients,
repeated layers and operator residual/aggregation variants. A real-data CUDA
run is still required to establish CUDA/NCCL operation and model-level memory
behavior. Persistent node/edge sharding, mixed precision, multi-step
checkpointing and performance tuning are further integration stages.

## Local validation and its limits

The focused owner and CLI checks need the project's installed dependencies:

```bash
python -m pytest --noconftest \
  tests/test_partition_owners.py tests/test_graph_parallel_cli.py -q
```

Observed result: 9 owner checks and 20 CLI/comparison checks passed. The
numerical suite normally uses Gloo. A socket-restricted environment can
explicitly substitute a **test-only** CPU FileStore transport:

```bash
NJORD_TEST_BACKEND=filetest python -m pytest --noconftest \
  tests/test_graph_parallel.py -q
```

Observed result: four CPU cases passed, two CUDA cases skipped. They cover
the real interaction operators and an actual GraphEFM training-method fixture,
including two autoregressive steps with checkpointing disabled.

To exercise the real configuration, datastores, DataLoader and model with
the same test transport, use the manual harness and a prepared owner plan:

```bash
NJORD_TEST_BACKEND=filetest python tests/run_graph_parallel_real_data.py \
  --config_path /data/sample_data/global_ocean_1.yaml \
  --graph global_hierarchical_graph \
  --partition-dir /runs/full-graph \
  --gp-output-dir /runs/real-data-fp32-validation \
  --gp-device cpu
```

The optional `--diagnostic-float64 --gp-rtol 1e-8 --gp-atol 1e-9` arguments
cast the model and floating batch tensors for a separate precision diagnostic.
This is a test harness override; the production entry point still accepts
only float32. Its report labels the override explicitly.

Both real-data checks passed with the small default model and geometric
ownership. In float32, the loss was identical, the largest prediction error
was `4.77e-7`, and the largest AdamW parameter error was `3.73e-9`.
The worst per-tensor gradient relative L2 error was `2.47e-5`; three of
41,620 gradient entries exceeded the pointwise tolerance, while every tensor
satisfied both documented bounds. The float64 diagnostic at `rtol=1e-8`,
`atol=1e-9` had a worst gradient relative L2 error of `4.64e-14` and no
pointwise gradient mismatches. This precision check supports the diagnosis
that float32 reduction order and cancellation explain those small entries.

The real-data checks use the public sample's 42,348 grid nodes and mesh levels
of 7,193 and 1,812 nodes, with all six edge relations. The transport substitution
does not validate Gloo/NCCL or CUDA, and none of these runs establishes
hardware scaling or memory savings.
