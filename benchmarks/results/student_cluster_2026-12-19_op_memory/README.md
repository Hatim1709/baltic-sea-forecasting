# Memory per operation, five checkpoint policies (student cluster, 2026-12-19)

What was measured: GPU memory after every operation of **one** training update
(forward, backward and the recomputation inside backward), for `off`,
`unroll`, `internal`, `unroll+internal` and `latent`. Job 17848, RTX 5060 Ti,
width 512, 2 autoregressive steps, deterministic mode on, update number 3 of
each launch, 5 launches per policy (fresh processes, seeds `20261219+launch`).
Tool: `neural_lam/op_memory.py`, run by `benchmarks/op_memory_run.py`, drawn
by `benchmarks/op_memory_plot.py`.

Contents: `op_memory/<policy>_r<k>/op_memory.json` (raw trace of every launch:
operation names, memory after each operation, where backward starts),
`op_memory/plots/` (figures as PNG and PDF, `op_memory_table.csv`),
`op-memory-17848.out` (job output). To redraw or redesign the figures from
the raw traces: `python benchmarks/op_memory_plot.py
benchmarks/results/student_cluster_2026-12-19_op_memory/op_memory`
(needs numpy and matplotlib).

## Results

| policy | peak above baseline, sampled (GiB) | where the peak is | operations | backward starts at op | true minus sampled peak (MiB) | largest gap between launches (MiB) | same operations in all launches |
|---|---|---|---|---|---|---|---|
| off | 11.19 | op 2817, forward | 8928 | 3061 | 883 | 171 | no, order only |
| unroll | 5.88 | op 9066, backward | 13452 | 3058 | 885 | 171 | no, order only |
| internal | 5.14 | op 4183, backward | 12250 | 3061 | 1055 | 174 | no, order only |
| unroll+internal | 3.43 | op 11469, backward | 15682 | 3058 | 1066 | 167 | no, order only |
| latent | 5.04 | op 9341, backward | 14410 | 3298 | 887 | 14 | yes |

The peaks themselves are reproducible: the lowest and highest launch of a
policy agree to about 0.01 GiB.

## How to read the figures

* x axis: operation number (not time). y axis: GPU memory held by tensors
  **above the baseline**, in GiB. Shaded region: backward, which includes the
  recomputation of checkpointed blocks. Marker: the peak. Line: median of the
  launches, band: minimum to maximum.
* **Baseline** = memory before the update starts: weights, optimizer state and
  the batch. It is about 0.75 GiB (implied by the earlier absolute peaks, not
  measured separately) and is subtracted, so the curves start at 0.
* **Sampled vs true peak.** Memory is read *after* each operation, so a
  temporary buffer that lives only inside one operation is not seen. The
  allocator's own maximum (`peak_true_mib`) is stored too. The difference is
  almost the same for all policies (about 0.9 GiB, 1.05 GiB for the two with
  per-layer checkpoints), so the sampled curves understate the real peak.
  Sampled peak + this offset + 0.75 GiB baseline reproduces the earlier
  absolute peaks of the Pareto runs (13115, 7675, 7080, 5335, 6815 MiB).
* **Saving versus `off`** with the true peak above baseline (12.05, 6.75,
  6.17, 4.47, 5.91 GiB): `unroll` 44 %, `internal` 49 %, `unroll+internal`
  63 %, `latent` 51 %. Quote these, not the sampled-curve ratios
  (47/54/69/55 %), which look better than the real values.
* **Recomputation cost** shows as extra operations: 1.37x (`internal`) to
  1.76x (`unroll+internal`) the operations of `off`. Operation counts are not
  times; the tracer slows the run, so no timing is shown.
* Where the peak sits: `off` at the end of forward; every checkpointing policy
  moves it into backward, where blocks are recomputed one after the other.
* `latent` is 11 % lower than `unroll` in absolute peak (6.65 vs 7.49 GiB).

## Why the operation sequences differ between launches (resolved)

Checked on the raw traces. In every policy except `latent`, some launches
(1 to 2 of 5) differ from the others in the same way:

* The **operations are the same** (same count, same multiset of names). Only
  the order differs, in 18 positions: six blocks of three adjacent operations
  (`add`, `new_zeros`, `index_add`) run in a different order, always inside
  backward. Six blocks fit the six processor layers (an inference from the
  count, not checked in the code).
* `new_zeros` + `index_add` is the gradient of a gather over edges (it adds
  per-edge gradients into a node tensor). Two such gradient branches are
  independent of each other, so the autograd engine may run either first.
  The launches fall into two variants; which one a launch gets is not under
  our control and is not tied to the seed in any obvious way (not
  investigated further). This explanation of the cause is a likely reading,
  not verified.
* Effect: the order decides which of two large buffers exists first, so memory
  differs locally by up to about 170 MiB (the size of one node tensor in
  flight) at those operations, which is the "largest gap" column. It hardly
  touches the peak: `internal` peaks at 5.137 GiB in three launches and 5.146
  GiB in the two with the other order (9 MiB), `unroll` 5.8827 vs 5.8832 GiB
  (0.5 MiB), `off` and `unroll+internal` are identical.
* Smaller gaps of about 28 MiB between launches with identical sequences are
  tensors that Python frees one operation later in some launches (memory is
  read after an operation, so a free appears at the next one).
* `latent` showed only the 14 MiB kind: all five launches ran in the same
  order. Why only `latent` is unaffected was not investigated.

**Consequences.** The memory conclusions above stand: peaks agree within
9 MiB. The plotted median and band are computed per operation index, so around
the reordered blocks the band shows the two variants, not noise. The figure
caption and `op_memory_table.csv` (`same_operations_any_order`,
`distinct_orders`, `positions_moved_max`, `first_difference_at_op`) now state
this instead of claiming identical sequences. No fix is needed for the
results. If a cleaner figure is wanted for the report, either quote the
reorder in the caption (done) or draw only launches of the same variant; the
engine's order cannot be forced from our code without changing the training
step, which we do not recommend for a measurement tool.
