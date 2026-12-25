# Piora, 24 to 25 December 2026: Pareto study with compiled checkpointing

Repeat of the final study (`../piora_2026-12-21_final/`), in which all 127 launches that combined `--compile_layers` with checkpointing failed. Run by Hatim (with Claude). Design, expectations and rule were written before the first launch: `benchmarks/PARETO.md`, "Repeat with working compiled checkpointing".

| Study | Data / model | Variants × launches | Completed | GPU |
| --- | --- | --- | --- | --- |
| `nondet_fixed` | 1 degree, width 1024, T = 1, 2, 6 | 54 × 8 = 432 | 432 | A100 80GB PCIe, T=6 on piora1, T=1 and 2 on piora2 |
| `q025_fixed` | 0.25 degree, width 256, T = 1, 2 | 23 × 3 = 69 | 69 | same, piora1 |
| `nondet_nested` | add-on: compiled `unroll+internal`, `latent+internal` | 18 × 8 = 144 | 144 | same, piora2 |
| `q025_nested` | the same at 0.25 degree | 12 × 3 = 36 | 36 | same, piora1 |

One launch is a fresh process with 5 warm-up and 20 measured updates. Jobs 113354 to 113358 (code `3e12b1f`) and 113360 to 113364 (code `03e53e5`).

## Plots

`combined/` pools each study with its add-on (`pareto_collect.py --study nondet_compiled` / `q025_compiled`). Squares are compiled.

![1 degree](combined/nondet/plots/pareto.png)

![0.25 degree](combined/q025/plots/pareto.png)

## Results

**Compiling always pays.** Each of the 35 compiled points is faster than its eager twin (the 95 % intervals do not overlap) and needs less memory, so by the rule it replaces the twin. Compiled time divided by eager time, and the same for peak memory:

| | Time | Peak memory |
| --- | --- | --- |
| 1 degree, `off` and simple policies | 0.70 to 0.80 | 0.85 to 0.95 |
| 1 degree, nested policies | 0.71 to 0.75 | 0.84 to 0.86 |
| 0.25 degree, `off` and simple policies | 0.63 to 0.71 | 0.78 to 0.87 |
| 0.25 degree, nested policies | 0.60 to 0.63 | 0.77 to 0.79 |

**Only compiled variants are on the frontier.** From least memory to fastest, time per update and peak allocated memory:

| | Frontier |
| --- | --- |
| 1 degree, T=1 | `latent+internal` 317 ms / 7.4 GiB, `internal` 237 / 7.8, `off` 192 / 13.2 |
| 1 degree, T=2 | `latent+internal` 609 / 7.9, `unroll+internal` 585 / 8.2, `internal` 466 / 11.4, `latent@k1` 443 / 13.2, `unroll@k1` 422 / 13.2, `off` 366 / 22.7 |
| 1 degree, T=6 | `latent+internal` 1767 / 8.0, `unroll+internal` 1724 / 8.3, `latent` 1427 / 11.7, `unroll` 1341 / 13.2, `unroll@k5` 1296 / 13.3, `unroll@k3` 1200 / 32.3, `off` 1044 / 61.0 |
| 0.25 degree, T=1 | `latent+internal` 679 / 15.1, `internal` 547 / 16.2, `off` 466 / 28.0 |
| 0.25 degree, T=2 | `latent+internal` 1362 / 15.5, `unroll+internal` 1262 / 16.7, `latent` 1224 / 24.5, `internal` 1066 / 26.0, `off` 919 / 53.4 |

For comparison, eager `off`: 242 ms / 14.6 GiB, 463 / 25.3, 1356 / 68.2 at 1 degree and 657 / 32.9, 1300 / 61.5 at 0.25 degree.

- **Compiled `internal` is faster than eager `off` at 0.25 degree**, with less than half of its memory (T=2: 0.82 times the time, 0.42 times the memory).
- **At 1 degree and T=6, compiled `unroll@k5` is as fast as eager `off`** (1296 against 1340 ms in the same session) with 13.3 instead of 68.2 GiB.
- `latent+internal` stays the variant with the least memory everywhere.

## Expectations against results

| Expected | Result |
| --- | --- |
| All launches complete apart from out of memory | Yes, 681 of 681 |
| Compiled/eager time 0.75 to 0.88 | **No, more is saved**: 0.63 to 0.80 |
| 5 to 15 % less memory | At 1 degree yes, at 0.25 degree more (13 to 22 %) |
| Eager variants as in the first run: time within 3 % | **No**: at T=1 and T=2 (1 degree) up to 10 % faster than in the first run, at T=6 1 to 4 % faster; at 0.25 degree within 4 % |
| Eager memory within 0.1 GiB of the first run | Yes |
| Nested, compiled/eager: time 0.6 to 0.8, 10 to 25 % less memory | Yes |
| Constant peak memory | Yes: from update 2 to 25 it grew by at most 49 MiB in all 681 launches |

The first run had other users' jobs on the same nodes, which may explain the difference in time; this was not checked. Compare times only within this study.

## Limits

- **Two versions of the code.** The main study ran before the fix of the memory growth, the add-on with it. The fix passes one tensor as a view, also in the simple compiled policies. `internal+compile` ran in both sessions: relative to `off` it took -1.1, -0.7 and +1.6 % (T = 1, 2, 6) and +2.7 and +1.5 % (0.25 degree) more time with the fix. No clear effect, at most about 3 %.
- **Two sessions in one plot.** At T=6 the add-on ran on another node, and all four variants measured in both sessions were 2.5 to 4.6 % slower there. The nested compiled points at T=6 are therefore drawn a few percent too slow against the others. The ratios above for nested policies come from the add-on session alone.
- **0.25 degree has 3 launches per point**, so its intervals are rough. One point misses the 5 % precision target (T=1 `latent+compile`, 5.1 %). Drift between the first and second half of the launches reaches 9 % (T=2 `unroll+selective`), see `collect_report.txt`.
- One GPU, torch 2.6, synthetic short runs. Not tested: torch 2.8, compiled selective policies, forecast quality.

## Contents

`<study>/<stage>/` holds the design, the environment and a session folder with one folder per launch (command and step measurements), without wandb folders, checkpoints and training logs. `job_logs/` holds the job file and `leak/`, the scripts of the diagnosis (job 113353) and of the check of the fix (job 113359) of the memory growth, see `benchmarks/POLICIES.md`.
