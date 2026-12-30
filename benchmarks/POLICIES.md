# The checkpointing policies: idea and main results

> **What changed with the final version (30 December 2026).** The three
> `selective` policies were removed from `train_model`: none of them was on the
> memory/time frontier of the final study. The default is `--ckpt_policy auto`, which
> picks the fastest policy that fits into the GPU's memory
> (`docs/graph_parallel.md`, "Checkpoint policy `auto`"). Compiled layers are on
> and deterministic mode is off by default. The text below describes the studies
> as they were run; the branch `global-model` has the code to repeat them.

One page per question: *what does each policy do, what does it cost, and
when is it the right one?* Details and raw numbers are in the Background section below
(first A100 study), `results/piora_2026-12-15_pareto/` (Pareto study) and
`PROFILING.md` (profiling). The trick of skipping the last step is
explained separately in `LAST_STEP.md`.

## Words used here

- **Forecast step**: one autoregressive step of the model (T steps are
  trained at once). **GNN layer**: one message-passing layer; one forecast
  step runs 21 of them.
- **Activations**: the intermediate values of the forward pass that backward
  needs. Keeping all of them is what uses the memory (about 10.7 GiB per
  forecast step at 1°, width 1024).
- **Checkpointing**: throw activations away in the forward pass and compute
  them again ("recompute") when backward needs them. Memory goes down, time
  goes up by the extra forward pass.
- **Pareto frontier**: the policies that no other policy beats on both memory
  and time.

## Setup of the numbers

A100 80 GB (Piora), 1° grid, width 1024, bf16, `deterministic=True`
(hard-coded in `train_model.py`; see "Caveats"). 8 launches per point (fresh
process each), 95% bootstrap intervals are in
`results/piora_2026-12-15_pareto/collected/pareto_points.csv` and are about
+-0.3% on time. Time per update in ms, peak GPU memory in MiB.

| policy (flag) | T=1 | T=2 | T=6 |
|---|---|---|---|
| `off` | 732 / 18,719 | 1,442 / 29,691 | 4,266 / 73,541 |
| `unroll` | 1,306 / 18,151 | 2,584 / 18,734 | 7,708 / 18,814 |
| `unroll` without the last step (`@k(T-1)`) | = `off` | 2,008 / 18,747 | 7,143 / 18,826 |
| `internal` | 1,274 / 13,504 | 2,554 / 17,217 | 7,587 / 32,028 |
| `selective` | 1,261 / 15,496 | 2,521 / 21,857 | 7,478 / 47,269 |
| `unroll+internal` | 1,868 / 13,525 | 3,659 / 13,988 | 11,002 / 14,080 |
| `unroll+selective` | 1,837 / 16,400 | 3,621 / 19,074 | 10,915 / 29,762 |

## `off`: no checkpointing

Keep everything. Fastest; memory grows linearly with T (+10.7 GiB per step).
At 80 GB it fits up to T=6.

## `unroll`: checkpoint each forecast step

**Idea.** Wrap every whole forecast step in a checkpoint. Between steps only
the small state is kept. In backward, one step at a time is recomputed and
differentiated, then freed.
**Result.** Memory is flat in T: 18.3 GiB at T=2 and 18.4 GiB at T=6 (+20 MiB
per extra step) instead of 71.8 GiB for `off` at T=6. Time is 1.8x `off`, the
price of one extra forward pass. Useless at T=1 (one step: its own recompute
peak equals the original peak, 17.7 vs 18.3 GiB, and 1.78x time).

## Partial unroll: `--ckpt_unroll_steps K` (label `@kK`)

**Idea.** Checkpoint only the first K steps and keep the rest stored. Every
step kept stored saves one forward pass and costs one step's memory, so K is a
dial between `off` (K=0) and `unroll` (K=T). `plan_unroll_steps.py` picks K
for a memory budget.
**Result (T=6, first measured here).** A straight line from `off` to `unroll`:

| K | time (ms) | peak (MiB) |
|---|---|---|
| 1 | 4,872 | 62,598 |
| 2 | 5,423 | 51,653 |
| 3 | 5,970 | 40,714 |
| 4 | 6,589 | 29,772 |
| 5 | 7,143 | 18,826 |

Each extra checkpointed step: -10.7 GiB for +550 to 620 ms. The planner's
prediction for K=3 (40,654 MiB, 1.4x) was off by 0.15% in memory and matched
in time (1.40x). K=T-1 is the best partial setting and is strictly better than
plain `unroll`: see `LAST_STEP.md`.

## `internal`: checkpoint each GNN layer

**Idea.** Wrap each of the 21 layers of a step in a checkpoint. Inside a
layer, activations are thrown away; only the layer inputs are kept.
**Result.** Same time cost as `unroll` (1.77x at T=2) but memory still grows
with T (+3.6 GiB per step: 13.2, 16.8, 31.3 GiB at T=1, 2, 6). It is the best
single policy at T=1 (-28% memory for 1.74x) and slightly better than
`unroll` at T=2 on memory (not on time).

## `selective`: save the expensive parts, recompute the cheap ones

**Idea.** PyTorch's selective activation checkpointing (SAC): per layer,
matrix-multiplication results are kept, everything else is recomputed.
**Result.** Slightly cheaper than `internal` in time at T=1 (1.72x vs 1.74x)
but it saves less memory (-17% at T=1, +6.2 GiB per step). Dominated by
`internal` at T>=2. The hoped-for time saving from recomputing only cheap
operations did not show up; probably because the model is limited by memory
bandwidth rather than by arithmetic, so the matrix products are not the
expensive part (consistent with the width-512 profile, not tested directly).

## Nested: `unroll+internal` and `unroll+selective`

**Idea.** Step checkpoint outside, layer checkpoints inside. During the
recompute of a step the layers are thrown away again.
**Result.** `unroll+internal` is the **memory floor**: about 13 to 14 GiB at
every T (13.2, 13.7, 13.8 GiB), for 2.5 to 2.6x `off` in time. At T=6 going
from `unroll@k5` (18.4 GiB, 7.1 s) to this floor saves 4.6 GiB and costs
3.9 s, the
steepest part of the frontier. `unroll+selective` is dominated: no lower
peak than `unroll` and its memory grows with T (the matmul results kept by the
inner checkpoints live in the outer checkpoint's cache,
`test_nested_selective_keeps_matmul_outputs_of_every_step`).

## `latent`, `latent+internal`, `latent+selective`: cut the step at the latent

**Idea.** GraphEFM draws a latent variable in the middle of each step. With
`latent`, the step is checkpointed as two blocks instead of one: block 1 =
embeddings + encoder (ends in the mean and spread of the latent), block 2 =
the rest (random draw, decoder, prior, KL, likelihood). Backward recomputes and
frees one block at a time, so the peak is the larger block, not the whole step.
Only the small latent tensors cross the boundary. The random draw is in block
2, so the recompute draws the same noise. Only for GraphEFM; other models
refuse the policy with a clear error.
**Result (student cluster, RTX 5060 Ti, width 512, T=2, 2 launches; A100 run
still to do).** `results/student_cluster_2026-12-16_latent/`:

| policy | time (ms) | peak (MiB) | vs `unroll` / `unroll+internal` |
|---|---|---|---|
| `unroll` | 2,591 | 7,675 | |
| `latent` | 2,616 | 6,815 | -11% memory, +1.0% time |
| `unroll+internal` | 3,598 | 5,335 | |
| `latent+internal` | 3,632 | 5,160 | -3% memory, +1.0% time |

The audit passed (layer runs exactly as for `unroll`, 4 step blocks at T=2).
The first-update loss is bit-identical to `off`; later losses differ by up to
0.045% (rounding in the order the gradients are added; `unroll` matches
exactly). The gain is smaller than the roughly 30% I expected: the decoder
side seems to be most of a step, so the peak is set by the bigger block (not
yet checked with a profile). It does not combine with the last-step trick
(the stored last step would again set the peak). Verdict: small, correct,
cheap; worth an 8-launch A100 run for the report, not worth more tuning.

## `--compile_layers` (a switch, not a policy)

`torch.compile` of the GNN layers. Student cluster, 18 December
(`results/student_cluster_2026-12-18_compile/`, torch 2.8, width 512): it works
with `off`, `unroll`, `internal` and `latent`, and gives 18 to 24% less peak
memory (`unroll` 7,675 to 6,012 MiB at T=2). It fails for nested policies
(`unroll+internal`, `latent+internal`: `CheckpointError`, also on the A100 with
torch 2.6) and for every selective policy (compiler backend error). `train_model`
refuses those at start-up with the reason and the fix
(`checkpointing.compile_conflict`). Time: compile only looks 4.5x faster in
deterministic mode, where eager is 2.7x slower than without determinism and the
compiled run is not; without determinism `unroll` is 0.63x (809 to 509 ms).
Compare eager and compiled only in the same mode. On the A100, `off+compile`
(T=6, deterministic, torch 2.6) was 0.934x time, 0.90x memory.

**Final A100 study (Piora, torch 2.6.0, 20 to 21 December, non-deterministic;
`results/piora_2026-12-21_final/`):** `off+compile` works and is the fastest
variant at every T (0.78 to 0.82x the time of `off`, about 10% less memory). Every
combination of `--compile_layers` with a checkpointing policy FAILED on that
machine, including the plain ones (`unroll`, `unroll@k`, `internal`, `latent`,
`latent@k`): `CheckpointError`, "a different number of tensors was saved during
the original forward and recomputation", in all 127 launches (112 at 1 degree,
15 at 0.25 degree). The student-cluster check above (torch 2.8) had passed
those plain combinations, so **compile plus checkpointing is only usable with
`off`; for the other policies it is not working** on the machine of the final
study. The difference between the two machines (torch 2.6 vs 2.8) is a
possible reason, not tested. The start-up guard (`compile_conflict`) still
allows the plain combinations; it was not changed. No compiled checkpointing
point exists in the final Pareto plot.

**Update, 24 December:** the cause is found and fixed. Lightning wraps the model in
DistributedDataParallel on one GPU too. In its forward pass `torch.compile` splits
a graph at DDP's gradient buckets, in a checkpoint's recomputation it does not,
so the two saved different tensors. `compile_layers` now switches the splitting
off. With it off, `unroll`, `internal` and `latent` train compiled on the A100 with
torch 2.6, with constant memory. torch 2.8 was not retested.

**Compiled nested policies (`unroll+internal`, `latent+internal`) lost memory in every
update on one GPU** (18, 28, 38, 47, 57 GiB in the first five updates of
`latent+internal` at 0.25 degree). A layer inside one mesh level gets the same tensor
as senders and receivers; compiled and inside two nested checkpoints, it kept that
tensor after backward. `compile_layers` now passes the receivers as a view. With it the
peak is constant over 25 updates (Piora job 113359: T=6, width 1024, `latent+internal`
8.0 GiB and 1673 ms compiled, 9.4 GiB and 2361 ms not compiled; one launch each). In
graph-parallel training the two tensors are different, so it was never affected. The
guard refuses the selective policies only.

## Which one to use

| situation | use |
|---|---|
| everything fits | `off` (`off+compile` is 7% faster) |
| T=1, memory is short | `internal` (-28%, 1.74x) or, for less loss of speed, `selective` (-17%, 1.72x) |
| T>=2, memory is short | `unroll` with `--ckpt_unroll_steps T-1`, or smaller K from the table if more memory is available |
| as little memory as possible | `unroll+internal` (13 to 14 GiB at any T, 2.5x) |
| a bit less than `unroll`'s memory | `latent` (about -11%, +1% time; not yet measured on the A100) |

## Not built

Per-region planner (decided against: cost per GiB stored is about equal
everywhere, `PROFILING.md`), the Jane Street algorithm, offloading to
CPU, checkpointing of halo exchanges on several GPUs (see `ROADMAP.md` and
the graph-parallel code on `global-model`).

## Caveats

- All A100 runs used `deterministic=True`, which makes updates about 4x slower
  than the setting the other project benchmarks use and can change the
  ratios between policies. The frontier should be re-checked with it off.
- One GPU model, one graph (1°), one width; one node, intervals are over
  launches. Latent numbers are from a small card, 2 launches.
- Peak memory is `torch.cuda.max_memory_allocated`; the allocator reserves
  about 5-10% more (`peak_reserved_mib` in the CSVs).

## Background (from the first A100 study, 2026-11-20, job 87918)

First study: 3 launches per policy at T=4 and T=6, torch 2.6.0+cu124; raw
outputs in `results/piora_2026-11-20/`. Superseded by the 8-launch Pareto
study above where numbers differ.

- **Memory model.** Peak = S + T*a with a about 10.7 GiB per step for `off`.
  The fitted S (about 7.8 GiB) is more than weights and optimizer: weights
  and optimizer are small (`PROFILING.md`) and about 30% of a one-step peak
  is short-lived temporary buffers. `unroll` pays S plus one step because only
  the small state between steps is stored (about 20 MiB per extra step).
- **Growth per extra step (A100, MiB at T=2/4/6):** `off` 29692 / 51619 /
  73540 (~10.7 GiB); `selective` 21859 / 34567 / 47270 (~6.2 GiB); `internal`
  17218 / 24626 / 32028 (~3.6 GiB); `unroll` 18734 / 18780 / 18814;
  `unroll+selective` 19074 / 24418 / 29763 (~2.7 GiB).
- **Why `unroll+selective` grows per step.** Selective checkpointing keeps
  matmul outputs in its own cache, which the outer step checkpoint does not
  release before backward (CPU test
  `test_nested_selective_keeps_matmul_outputs_of_every_step`). It is dominated.
- **Extrapolated fit on 80 GB (single policy):** `off` up to T=6, `selective`
  about T=11, `internal` about T=19, `unroll` unbounded (one step must fit).
- **torch.compile history.** It needed `CC=/usr/bin/gcc CXX=/usr/bin/g++` on
  Piora. The 84 graph breaks came from `num_rec = edge_index[1].max() + 1`
  being a tensor where PyG's scatter needs an int; fixed with `int(...)`
  (`d1a7b05`), zero graph breaks and same gradients afterwards. Compiling the
  layers at width 512 gives 8-9% less time and 8-12% less memory
  (`PROFILING.md`); with checkpointing it still fails (see above).
- **Caveats.** The paper trains mostly with T=1 (T=7 only in the last
  fine-tuning, about 1,970 of 8,930 GPU hours) at 0.25 degree; the 1.8x
  recompute cost may not transfer. Recompute costs about 0.78 of a
  forward+backward step.
