# Student cluster, 16 December 2026: quick check of the latent split

First run of `latent` and `latent+internal` on a GPU (run by Nils). It checks
that the new policies work and gives a first memory/time comparison. It is a
small run (2 launches, 5 measured updates after the warm-up), so use it as a
check and a hint, not as report data; the A100 Pareto setting (8 launches) is
still to be done.

| | |
|---|---|
| Cluster, GPU | ETH D-INFK student cluster, `--gpus=5060ti:1` (RTX 5060 Ti, 16 GiB) |
| Code | project fork, branch `nils` with the latent split (`c6e3903` or later); the exact commit is the first lines of the job output on the cluster and was not copied |
| Workload | GraphEFM, 1° sample data, width 512, T=2, bf16 as in the runner; `--skip_reference_check`, so not comparable with the Piora numbers except as ratios |
| Command | `latent_quick.sbatch` (same folder) |
| Raw output | `/scratch/users/nkienle/njord-data/latent_quick/ckpt_policy_20261216T192846Z/` on the cluster (launch folders, logs); not copied here |

## Files

- `summary.csv`, `summary.md`: the runner's summary table (copied verbatim).
- `launches_audit.txt`: per-launch counters, loss difference to `off`, audit
  result (taken from `launches.csv`).
- `loss_first_steps.txt`: the loss per update for `off` and `latent`.

## Results

| policy | time (ms) | peak (MiB) | memory vs `off` |
|---|---|---|---|
| off | 1,456 | 13,115 | 1.00 |
| unroll | 2,591 | 7,675 | 0.585 |
| unroll@k1 (last step not checkpointed) | 2,006 | 7,685 | 0.586 |
| unroll+internal | 3,598 | 5,335 | 0.407 |
| latent | 2,616 | 6,815 | 0.520 |
| latent+internal | 3,632 | 5,160 | 0.393 |

1. **It works and the audit passes** for all 12 launches: `latent` runs the GNN
   layers as often as `unroll` (84 = 2N at T=2) and starts 4 step blocks
   (2 per step); `latent+internal` 126 layer runs, 84 layer blocks, 4 step
   blocks.
2. **Memory:** `latent` -11% against `unroll` (6,815 vs 7,675 MiB) for +1.0%
   time; `latent+internal` -3% against `unroll+internal`. Smaller than the
   roughly 30% that was expected.
3. **Same results up to rounding:** the loss of update 0 is identical to
   `off`; later updates differ by up to 4.5e-4 relative (identical in both
   repeats and both latent policies). `unroll` and `unroll+internal` match
   `off` exactly. The likely cause is the order in which the gradients of the
   shared graph embeddings are added (they now arrive from two blocks), not a
   change in the computation; this was not tested further.
4. **Replicates the last-step finding** (`LAST_STEP.md`): `unroll@k1` is 22.6%
   faster than `unroll` for +10 MiB.
