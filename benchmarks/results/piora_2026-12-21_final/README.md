# Piora, 20 to 21 December 2026: final Pareto study (`nondet`) and 0.25 degree add-on (`q025`)

Run by Hatim (with Claude) with the design of `1527d0d` ("Final Pareto study design", 19 December), `STUDY=nondet` and `STUDY=q025` of `benchmarks/piora_pareto.sbatch`. Both studies ran **without forced deterministic algorithms** (`--non_deterministic`). One NVIDIA A100 80GB PCIe per job: `nondet` on piora2, `q025` on piora1.

| Study | Data / model | Launches | Completed | Failed (all compile + checkpointing) |
| --- | --- | --- | --- | --- |
| `nondet` | 1 degree, width 1024, T = 1, 2, 6, 8 launches per variant | 432 | 320 | 112 |
| `q025` | 0.25 degree, width 256, T = 1, 2, 3 launches per variant | 63 | 48 | 15 |

`collected/` was produced again with `pareto_collect.py` from `f13adce`, which compares against the chosen study's design. The numbers are identical to the job's own `collect`; only the "MISSING/SHORT" report changed. Plots: `*/plots/pareto.png`, `pareto.pdf`, `pareto_table.csv`. Job outputs and the wrapper used: `job_logs/`.

## Plots

![nondet](nondet/plots/pareto.png)

![q025](q025/plots/pareto.png)

## `nondet`: 1 degree, width 1024 (time per update, peak allocated memory)

| T | Fastest | Memory saving path (frontier) | Dominated |
| --- | --- | --- | --- |
| 1 | `off+compile` 208 ms / 13.2 GiB; `off` 267 / 14.6 | `selective` 325 / 10.9, `internal` 331 / 9.2, `latent+internal` 450 / 8.9 | `unroll` 365 / 14.0, `latent` 384 / 12.3 |
| 2 | `off+compile` 395 / 22.7; `off` 486 / 25.3 | `unroll@k1` 591 / 14.6, `internal` 626 / 12.8, `unroll+internal` 792 / 9.6, `latent+internal` 815 / 9.3 | `unroll` 677 / 14.6, `latent` 711 / 12.9 |
| 6 | `off+compile` 1114 / 60.9; `off` 1362 / 68.2 | `unroll@k1` … `unroll@k5` 1455 → 1830 ms (57.5 → 14.7 GiB), `unroll` 1912 / 14.7, `latent` 2007 / 13.0, `unroll+internal` 2354 / 9.7, `latent+internal` 2454 / 9.4 | `internal` 1815 / 27.3, `selective` 1710 / 42.0 |

Main points:

- **Turning off deterministic mode makes every update 2.7 to 4 times faster** than in the first study (T=6 `off` 4266 → 1362 ms, `unroll` 7708 → 1912 ms; T=1 `off` 732 → 267 ms). The ordering of the policies stays roughly the same.
- **`off+compile` is the fastest variant at every T**: 0.78 to 0.82 times the time of `off`, with about 10 % less memory.
- **At T=6, `unroll@k5` is 4 % faster than `unroll` at the same memory** (1830 [1812, 1849] ms against 1912 [1885, 1941] ms, 14.70 against 14.69 GiB), as in the first study. Checkpointing the last step buys nothing.
- **Partial unroll is close to linear at T=6**: each further checkpointed step costs 85 to 100 ms and saves 10.7 GiB.
- **The latent split saves a little memory for a little time**: `latent` uses 1.7 GiB less than `unroll` at T=6 for 5 % more time, and `latent+internal` is the lowest-memory point everywhere (9.4 GiB at T=6, 4 % slower than `unroll+internal` for 0.34 GiB less).
- **At T=1 and T=2, `unroll` is dominated**: `internal` and `selective` are faster and use less memory. `unroll@k1` is better than `unroll` at T=2.

## `q025`: 0.25 degree, width 256 (3 launches per point, so intervals are rough)

| T | Points |
| --- | --- |
| 1 | `off+compile` 491 ms / 28.0 GiB, `off` 662 / 32.9, `internal` 830 / 20.8, `latent+internal` 1111 / 19.7; `unroll` 882 / 32.8 dominated |
| 2 | `off` 1307 / 61.5, `unroll@k1` 1533 / 33.4, `internal` 1672 / 30.6, `latent` 1824 / 29.0, `unroll+internal` 2089 / 21.3, `latent+internal` 2218 / 20.1; `unroll` 1724 / 33.1 dominated |

- **`off` still fits at T=2** (61.5 GiB of 80), unlike the expectation in `PARETO.md` that it would run out of memory beyond T=1. At T=3 it would not fit.
- The ordering is the same as at 1 degree: `internal` before `unroll`, `latent+internal` lowest memory.

## Problems

1. **Every combination of `--compile_layers` with checkpointing fails** in the first backward pass with `torch.utils.checkpoint.CheckpointError: A different number of tensors was saved during the original forward and recomputation` (for example 585 tensors in the recomputation). This holds for all 14 such variants of `nondet` and all 5 of `q025`: not only the nested and selective policies, which the start-up check refuses, but also plain `unroll`, `unroll@k`, `internal`, `latent` and `latent@k` with compile. Only `off+compile` works. Logs: `*/t*/*compile*_r*/train.log`. **Fixed after this study, on 24 December: see `benchmarks/POLICIES.md`, `--compile_layers`.**
2. **The plot of `nondet`**: the "Failed, no result" line is longer than one panel, overlaps the neighbouring panels and squeezes the layout (`nondet/plots/pareto.png`). Wrapping that line or moving it under the panel would fix it.
3. **Drift**: some points differ by more than 2 % between the first and the second half of their launches, up to +12.9 % (T=2 `selective`) and +7.8 % (T=1 `latent`), listed in `collected/collect_report.txt`. Other users' jobs were running on the same nodes during the study, which may explain it. Treat differences of a few percent between neighbouring points with care.
4. **What went wrong on our side, now fixed and kept on record**:
   - The first attempt (20 December) ran both studies in the same work folder at once. The runner then found two `step-measurements-*.csv` per launch and marked 4 launches of `nondet` and 3 of `q025` as failed; `q025` then crashed while reading the other job's file (`KeyError: 'step'`). Fixed by giving each study its own `WORKDIR`. Those launches were run again (`RETRY_FAILED=1`); the failed attempts are kept as `*.attempt-N`.
   - On 20 December the disk of `/scratch` filled up (`last.ckpt` of every launch, about 1.5 GB each) and both jobs stopped. All checkpoints were deleted and the rest ran with a wrapper (`job_logs/pareto_wrap.sbatch`) that removes each `last.ckpt` two minutes after it is written. Your `f13adce` (`--no_checkpoints`, disk guard) makes this unnecessary in future.
   - The stage status of the job output says `FAILED` for every benchmark stage, because a stage counts as failed when any of its launches fails its audit. All failures are the compile + checkpointing launches of point 1.

## What is in this folder

Everything the studies wrote, except the wandb folders, model checkpoints and the `train.log` of launches that completed (each launch keeps its `command.txt` and step-measurement CSV; failed launches keep their log).
