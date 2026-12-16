# Piora, 15 to 16 December 2026: memory/time Pareto study

Run by Hatim (with Claude) on Nils' study design ([`benchmarks/PARETO.md`](../../PARETO.md)), fork branch `nils` at `ec31f64`, unchanged. piora2, one NVIDIA A100 80GB PCIe.

| Job | What | Outcome |
| --- | --- | --- |
| 104103 | quick check: `selftest env preflight roofline work` | all passed except `selftest` (see problem 4) |
| 104171 | full study, first 6 h | `profile`, `t6_main` done, `t2_main` started; ended at the time limit |
| 104172 | resubmission | `t2_main`, `t1_main` done; `t6_compile` partly failed (problem 2); `collect` done |
| 104173 | resubmission | nothing left except the failed parts; `collect` crashed (problem 3), the files of 104172 are kept |

240 launches in total, 8 per point (16 for `T=6 off`, `unroll` and `unroll+internal`, pooled from `t6_main` and `t6_compile` as the design says). Reference workload checked by the runner (`*/reference_check.txt`). Environment: `env/`. Project `main` at `8923e39` supplied `reference_workload.py` (via `NJORD_REFERENCE_WORKLOAD`, so the home checkout was not changed).

## Plot

![Pareto plot](plots/pareto.png)

`plots/pareto.pdf` (vector) and `plots/pareto_table.csv` were made with `benchmarks/pareto_plot.py --table`. Tables: `collected/pareto_points.csv`, `collected/pareto_ratios.csv`, `collected/collect_report.txt`.

## Main points

| T | Frontier (fastest first) | Remarks |
| --- | --- | --- |
| 1 | off 732 ms / 18.3 GiB → selective 1261 / 15.1 → internal 1275 / 13.2 | `unroll` is dominated (1306 ms, 17.7 GiB) |
| 2 | off 1442 / 29.0 → unroll@k1 2008 / 18.3 → internal 2554 / 16.8 → unroll+internal 3659 / 13.7 | `unroll` (2584 ms, 18.3 GiB) is a tie: better than `internal` in neither interval |
| 6 | off+compile 3967 / 64.6 → unroll@k1…k5 → unroll+internal 11002 / 13.8 | **`unroll@k5` beats `unroll`: 7143 [7117, 7168] ms against 7708 [7687, 7730] ms at the same 18.4 GiB** |

- **At T=6, `unroll` is not on the frontier.** Checkpointing only the first five of six steps saves 7 % of the time and costs no measurable memory (18,826 against 18,814 MiB). The peak is apparently set by something other than the last step's activations. This changes the planned statement "unroll is optimal for four or more steps": at T=6 a partial unroll is strictly better.
- **The partial-unroll path is almost linear** at T=6: each additional checkpointed step costs 550 to 620 ms and saves about 10.7 GiB (from `unroll@k1` 61.1 GiB down to `unroll@k5` 18.4 GiB).
- **`torch.compile` without checkpointing** (`off+compile`, T=6) is 0.934× the time of `off` [0.929, 0.940] with 0.90× the memory.
- **`internal` and `selective` grow with T** (13.2 → 16.8 → 31.3 GiB for `internal`), as in the pilot; `unroll` stays at about 18 GiB.

## Problems to look at before writing anything up

1. **Every launch ran in deterministic mode.** `neural_lam/train_model.py` on this branch hard-codes `pl.Trainer(deterministic=True)` (line 1176). Deterministic mode makes an update about 4 times slower (project findings log, F-048). For comparison: on project `main`, the reference update (T=2, checkpointing on) takes about 616 ms with deterministic mode off (F-048: 616 ms off, 2431 ms on); here `unroll` at T=2 takes 2584 ms. Deterministic mode mainly slows PyTorch's scatter and index kernels, so it can also change the *ratios* between policies, not only the absolute times. The frontier above is valid for deterministic training, not for the faster setting the other benchmarks now use.
2. **`torch.compile` with checkpointing fails.** All 16 launches of `unroll+compile` and `unroll+internal+compile` stopped with `torch.utils.checkpoint.CheckpointError: A different number of tensors was saved during the original forward and recomputation` (750 against 585 tensors). The training command still exited with code 0; the runner caught it through its audit (`audit_failed`). Logs: `t6_compile/*compile*/train.log`.
3. **The collector labels these launches "out of memory"** in its summary table (`collect_report.txt`, last section), although none ran out of memory. A second `collect` run (job 104173) crashed in `roofline_ceilings` with `TypeError: list indices must be integers or slices, not str`. It probably read its own earlier output `collected/roofline_bounds.json`, which is a list. The files of the first `collect` (job 104172) are complete.
4. **The `forward_work` self-test fails** with "a transpose/reshape view was counted as traffic". The test is wrong, not the counter: `x.t().reshape(-1)` of a 2-D tensor has to copy (project findings log, F-059). Use `x.t()` or `x.view(-1)`.
5. **Roofline bounds:** the measured backward time (143 ms) is below the "memory bound" of 337 ms computed from the gather bandwidth (`collected/roofline_bounds.json`, `fraction_of_bound` 2.35). So the traffic model counts more bytes than the backward actually moves, or the backward phase timer misses part of the work; the bound cannot be used as is. Also, the backward is timed at 143 ms against a forward of 580 ms, which is unusual and worth checking.
6. One launch (`t2_main/25_unroll-selective_r4`) was interrupted by the time limit of job 104171 and repeated, as designed; the interrupted attempt is kept as `25_unroll-selective_r4.attempt-1`.

## What is in this folder

Everything the job wrote, except the allocator snapshot `profile/unroll_t2/memory_snapshot.pickle` (about 20 MB, still on Piora under `/scratch/hatim1709/njord/runs/20261215-kolja-nils/nils-out/`), the wandb folders and the `train.log` of launches that completed (each launch keeps its `command.txt` and step-measurement CSV; failed and interrupted launches keep their log). `slurm-ckpt-pareto-*.out` are the job outputs.
