# The checkpointing policies: idea and main results

One page per question: *what does each policy do, what does it cost, and
when is it the right one?* The raw numbers are in
`results/piora_2026-12-24_compiled/`. `PROFILING.md` explains where the memory
goes, `LAST_STEP.md` why the last step needs no checkpoint.

## Words used here

- **Forecast step**: one autoregressive step of the model (T steps are
  trained at once). **GNN layer**: one message-passing layer. One forecast
  step runs 21 of them.
- **Activations**: the intermediate values of the forward pass that backward
  needs. Keeping all of them is what uses the memory (about 10.7 GiB per
  forecast step at 1°, width 1024).
- **Checkpointing**: throw activations away in the forward pass and compute
  them again ("recompute") when backward needs them. Memory goes down, time
  goes up by the extra forward pass.
- **Compiled**: with `--compile_layers`. **Eager**: without.
- **Pareto frontier**: the policies that no other policy beats on both memory
  and time.

## Numbers

A100 80 GB (Piora), torch 2.6, bf16, deterministic mode off, 24 to 25 December
2026. Each entry is time per update in ms / peak GPU memory in GiB. **Bold** is
on the frontier. 95% intervals are in
`results/piora_2026-12-24_compiled/combined/*/collected/pareto_points.csv`.

1°, width 1024, 8 to 16 launches per point:

| policy | T=1 eager | T=1 compiled | T=2 eager | T=2 compiled | T=6 eager | T=6 compiled |
|---|---|---|---|---|---|---|
| `off` | 242 / 14.6 | **192 / 13.1** | 463 / 25.3 | **366 / 22.7** | 1356 / 68.2 | **1044 / 61.0** |
| `unroll` | 342 / 14.0 | 240 / 12.6 | 647 / 14.6 | 484 / 13.2 | 1880 / 14.7 | **1341 / 13.2** |
| `unroll`, last step stored | = `off` | = `off` | 570 / 14.6 | **422 / 13.2** | 1769 / 14.7 | **1296 / 13.3** |
| `internal` | 324 / 9.2 | **237 / 7.8** | 614 / 12.8 | **466 / 11.4** | 1772 / 27.3 | 1329 / 25.9 |
| `latent` | 354 / 12.3 | 266 / 11.1 | 685 / 12.9 | 509 / 11.7 | 1956 / 13.0 | **1427 / 11.7** |
| `unroll+internal` | 422 / 9.2 | 310 / 7.8 | 784 / 9.6 | **585 / 8.2** | 2348 / 9.7 | **1724 / 8.3** |
| `latent+internal` | 421 / 8.9 | **317 / 7.4** | 810 / 9.3 | **609 / 7.9** | 2438 / 9.4 | **1767 / 8.0** |
| `selective` | 317 / 10.9 | n/a | 584 / 17.1 | n/a | 1660 / 42.0 | n/a |
| `unroll+selective` | 415 / 11.9 | n/a | 789 / 14.5 | n/a | 2196 / 25.0 | n/a |
| `latent+selective` | 417 / 11.2 | n/a | 783 / 13.8 | n/a | 2282 / 24.2 | n/a |

0.25°, width 256, 3 to 6 launches per point, so intervals are rough:

| policy | T=1 eager | T=1 compiled | T=2 eager | T=2 compiled |
|---|---|---|---|---|
| `off` | 657 / 32.9 | **466 / 28.0** | 1300 / 61.5 | **919 / 53.4** |
| `unroll` | 885 / 32.8 | 560 / 27.9 | 1727 / 33.1 | 1134 / 28.2 |
| `internal` | 825 / 20.8 | **547 / 16.2** | 1643 / 30.6 | **1066 / 26.0** |
| `latent` | 947 / 28.7 | 611 / 24.2 | 1834 / 29.0 | **1224 / 24.5** |
| `unroll+internal` | 1053 / 20.9 | 661 / 16.4 | 2099 / 21.3 | **1262 / 16.7** |
| `latent+internal` | 1094 / 19.7 | **679 / 15.1** | 2175 / 20.1 | **1362 / 15.5** |

Two more compiled points are on the 1° frontier: `latent@k1` at T=2 (443 / 13.2)
and `unroll@k3` at T=6 (1200 / 32.3).

## Which one to use

Always with `--compile_layers`, which was faster and smaller in all 35 tested
settings.

| situation | use |
|---|---|
| everything fits | `off` |
| T=1 or 2, memory is short | `internal` |
| longer rollouts, memory is short | `unroll` with `--ckpt_unroll_steps T-1`, or a smaller K if memory allows |
| as little memory as possible | `latent+internal` (7 to 8 GiB at 1°, at any T) |

## The policies one by one

**`off`.** Keep everything. Fastest. Memory grows linearly with T (+10.7 GiB
per step eager, +9.6 GiB compiled).

**`unroll`: checkpoint each forecast step.** Between steps only the small state
is kept. In backward, one step at a time is recomputed, differentiated and
freed. Memory is flat in T, for about 1.4x the time of `off` (1.3x if both are
compiled). Useless at T=1, where the recomputed step is as large as the original.

**Partial unroll: `--ckpt_unroll_steps K` (label `@kK`).** Checkpoint only the
first K steps. K is a dial between `off` (K=0) and `unroll` (K=T), and the points
in between lie on a straight line. At T=6, eager, each further step saves 10.7
GiB and costs 75 to 90 ms:

| K | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| ms | 1436 | 1520 | 1595 | 1678 | 1769 |
| GiB | 57.5 | 46.8 | 36.1 | 25.4 | 14.7 |

K=T-1 is better than plain `unroll`: same memory, less time (`LAST_STEP.md`).

**`internal`: checkpoint each GNN layer.** Only the layer inputs are kept. Costs
slightly less time than `unroll`, and much less memory at T=1, but memory still
grows with T (+3.6 GiB per step).

**`selective`: keep the matrix products, recompute the rest.** PyTorch's
selective activation checkpointing. Never on the frontier once layers are
compiled, and it cannot be compiled. The hoped-for time saving did not show up,
probably because the matrix products are not the expensive part of this model
(consistent with the profile, not tested directly). `unroll+selective` even grows
with T: the kept products live in the outer checkpoint's cache
(`test_nested_selective_keeps_matmul_outputs_of_every_step`).

**`latent`: cut the step at the latent variable.** GraphEFM draws a random
latent variable in the middle of each step. Block 1 is the embeddings and the
encoder, block 2 is the rest (random draw, decoder, prior, KL, likelihood).
Backward recomputes and frees one block at a time, so the peak is the larger
block, not the whole step. The random draw is in block 2, so the recompute draws
the same noise. Against `unroll` at T=6: 11% less memory for 4% more time (6%
compiled). The gain is limited because the second block is most
of a step (`results/student_cluster_2026-12-19_op_memory/`).

**Nested: `unroll+internal` and `latent+internal`.** While a step is recomputed,
its layers are thrown away again. The forward pass runs three times in total.
These have the lowest memory, nearly flat in T, for 1.6 to 1.8x the time of
`off` at 1° (1.4 to 1.7x at 0.25°). `latent+internal` is the smallest everywhere: 0.3 GiB less than
`unroll+internal` at T=6 for 2 to 4% more time.

## `--compile_layers` (a switch, not a policy)

`torch.compile` of the GNN layers. Takes 0.60 to 0.80 times the time and needs 5
to 23% less memory. It needs a working C and C++ compiler, on Piora
`CC=/usr/bin/gcc CXX=/usr/bin/g++`. The first update is slower while it compiles.

Two problems had to be fixed on 24 December (`neural_lam/compile_layers.py`):

- **`CheckpointError` in backward** (127 launches of the 20 December study).
  Lightning wraps the model in DistributedDataParallel on one GPU too. In its
  forward pass `torch.compile` splits a graph at DDP's gradient buckets, in a
  checkpoint's recomputation it does not, so the two saved different tensors.
  The splitting is now off.
- **Memory that grew with every update** for the two nested policies on one GPU.
  A layer inside one mesh level gets the same tensor as senders and receivers.
  Compiled and inside two nested checkpoints, it kept that tensor after backward.
  The receivers are now passed as a view, and the peak is constant.

The `selective` policies are still refused with a clear message
(`checkpointing.compile_conflict`). The fixes were not tested with torch 2.8.

Older fix: `num_rec = edge_index[1].max() + 1` was a tensor where PyG needs an
int and caused 84 graph breaks. `int(...)` removed them (`d1a7b05`).

## Correctness

Outputs and gradients equal those without checkpointing in the CPU tests. For
`latent` they are equal up to rounding, because gradients are added in another
order (`tests/test_latent_split.py`). On several GPUs every policy matches the
serial model in FP32 (project repo,
`experiments/results/2026-12-23-ckpt-policies-0p25/`).

## Caveats

- One GPU type, one width per resolution, short runs, no forecast quality.
- The compiled nested points come from a second session. At T=6 that session was
  2.5 to 4.6% slower, so they are drawn a little too slow there.
- Peak memory is `torch.cuda.max_memory_allocated`. The allocator reserves more
  (`peak_reserved_mib_max` in the CSV).
- Earlier A100 studies (20 November, 15 December) ran in deterministic mode,
  where updates are 2.7 to 4 times slower and checkpointing costs about 1.8x
  instead of 1.4x. Do not mix their times with the ones above. Deterministic mode
  is still the default of `train_model` on this branch.

## Not built

A planner per layer or region (`ROADMAP.md`), the Jane Street algorithm,
offloading to CPU.
