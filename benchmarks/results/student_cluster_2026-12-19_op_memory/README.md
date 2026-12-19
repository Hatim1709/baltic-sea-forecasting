# Memory per operation, five checkpoint policies (student cluster, 2026-12-19)

What was measured: GPU memory after every operation of **one** training update
(forward, backward and the recomputation inside backward), for `off`,
`unroll`, `internal`, `unroll+internal` and `latent`. Job 17848, RTX 5060 Ti,
width 512, 2 autoregressive steps, deterministic mode on, update number 3 of
each launch, 5 launches per policy (fresh processes, seeds `20261219+launch`).
Tool: `neural_lam/op_memory.py`, run by `benchmarks/op_memory_run.py`, drawn
by `benchmarks/op_memory_plot.py`.

**The raw data (25 `op_memory.json` files, the PNG/PDF figures and the job
output) is not in git.** It is kept by Nils (`op_memory_2026-12-19.tar.gz`).
Redraw or redesign with
`python benchmarks/op_memory_plot.py <folder with the 25 launch folders>`;
only the numbers below are stored here.

## Results

| policy | peak above baseline, sampled (GiB) | where the peak is | operations | backward starts at op | true minus sampled peak (MiB) | largest gap between launches (MiB) | same operations in all launches |
|---|---|---|---|---|---|---|---|
| off | 11.19 | op 2817, forward | 8928 | 3061 | 883 | 171 | no |
| unroll | 5.88 | op 9066, backward | 13452 | 3058 | 885 | 171 | no |
| internal | 5.14 | op 4183, backward | 12250 | 3061 | 1055 | 174 | no |
| unroll+internal | 3.43 | op 11469, backward | 15682 | 3058 | 1066 | 167 | no |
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

## Open point: operation sequences differ between launches

For four of the five policies the sequence of operations is not identical in
all five launches (`latent` is), by up to about 170 MiB at some operation
index, while the peak is unchanged. Because the curves are compared operation
by operation, a handful of extra or missing operations shifts the later part
of the curve, which is why the band is wider than the peak spread. The cause
is **not yet known**. Candidates: a data-dependent code path in the model or
loss, operations of the trainer inside the traced window (batch handling,
logging), or ordering in the autograd engine. The plotter now prints and
stores where the sequences first differ (`first_difference_at_op` in
`op_memory_table.csv` and a line per policy in the output); where that index
lies (start of forward, middle of forward, or in backward) separates these
candidates. The conclusions above do not depend on it, since the peaks agree.
