# Memory/time Pareto study

> **What changed with the final version (30 December 2026).** The three
> `selective` policies were removed from `train_model`: none of them was on the
> memory/time frontier of the final study. The default is `--ckpt_policy auto`, which
> picks the fastest policy that fits into the GPU's memory
> (`docs/graph_parallel.md`, "Checkpoint policy `auto`"). Compiled layers are on
> and deterministic mode is off by default. The text below describes the studies
> as they were run; the branch `global-model` has the code to repeat them.

**Status 2026-12-16: the study has been run** (Piora, 15 to 16 December;
results, plot and problems in `results/piora_2026-12-15_pareto/`). The summary
per policy is in `POLICIES.md`. The instructions below are kept to reproduce or
extend it (for example with `latent`).

**Question.** Is `unroll` (checkpoint every forecast step) close to optimal, in
the sense that a clearly faster policy needs much more memory, and a clearly
smaller one costs much more time?

**What "Pareto" means.** A policy is a point (peak GPU memory, update time).
Point A *dominates* B if A is better on both axes. The *Pareto frontier* is the
set of points nobody dominates. If every other policy lies on or behind that
frontier, no tested policy improves one axis for free.

This study collects the data for that plot, with 95% confidence intervals on
both axes, plus the bounds that explain *why* the frontier looks as it does.

## What the data can and cannot show

| Claim | Evidence in this study | Caveat |
|---|---|---|
| No tested policy beats the frontier | All 6 policies, partial unroll k=1..5, and `torch.compile` variants, with CIs; points marked `dominated` only when intervals are disjoint | "Tested" is not "all possible". Policies we did not build (per-region planner, latent split, offload) are not covered |
| Faster needs more memory | Partial unroll at T=6 traces a line from 18.8 to 73.5 GiB; each step kept stored buys time linearly | The line is measured at k=0..6, not proven for every schedule |
| Smaller needs more time | `unroll+internal` (memory floor) costs about 2.4x | Part of memory (weights, optimizer, temporary buffers) cannot be checkpointed away |
| The forward pass cannot get much faster | Roofline: measured peak bandwidth/compute (`roofline_probe.py`) vs counted work (`forward_work.py`) gives a lower bound on forward time | The byte count is an estimate (see the header of `forward_work.py`); custom fused kernels are not seen |
| Cost per GiB of stored activations is the same everywhere | `profile_peak.py` at width 1024 (per-region saved MiB and forward ms) | One profile, one GPU type |

It is a **systems result for this model, GPU and graph (1 degree, width 1024,
A100 80 GB)**, not a proof, and says nothing about forecast quality.

**Outcome (2026-12-15).** "`unroll` is optimal" does not hold as stated. At
T=1 `unroll` is dominated (it saves almost nothing); at T=2 it ties with
`internal` on memory; at every T the nested `unroll+internal` is the memory
floor (13 to 14 GiB) for 2.5x time; and `unroll` with the last step left
uncheckpointed (`unroll@k(T-1)`) is faster at the same memory
(`LAST_STEP.md`). What the data support: below about 18 GiB memory costs time
steeply (4.6 GiB for 3.9 s at T=6), above it every extra step kept stored
buys about 570 ms per 10.7 GiB, along a straight line from `unroll` to `off`.

## How the lecture material is used

| Technique (DPHPC) | Where |
|---|---|
| Confidence intervals, launch as sample unit (Hoefler & Belli rules 5, 7, 9) | `pareto_collect.py`: bootstrap over launches, 10,000 draws, fixed seeds; whole-launch resampling, never updates |
| Report unfavorable results (rule 2) | OOM and failed launches stay in `pareto_points.csv` (`n_oom`, `n_failed_other`); nothing is dropped |
| Arithmetic mean of costs, ratio of sums (rules 3, 4) | `pareto_ratios.csv`: sums over matched repeats inside one session |
| Check the distribution (rule 6), report drift | skew, CV, first-vs-second-half drift per point; flagged in `collect_report.txt` |
| Full environment (rule 9), timing/sync (rule 10) | `env` stage (nvidia-smi, clocks, pip freeze, git SHAs); the timer is the existing synchronized `StepMeasurements` |
| Performance bounds (rule 11), roofline (lecture 8) | `roofline_probe.py` (measured ceilings), `forward_work.py` (work), `roofline_bounds.json` |
| Interpretable plots (rule 12) | see "Building the plot" below |
| Memory/recompute model, bounds from a fitted model | to do after the data: fit `peak = S + (T - k)*a` and `time = T*t*(1 + r*k/T)` from the partial-unroll data and overlay it |

Not applicable here: isoefficiency and Amdahl scaling in the number of GPUs
(this is single-GPU). They become relevant for the partitioned-graph question
(recompute vs. halo communication).

## What is measured (design: `pareto_design.py`)

Reference workload; one **launch** = a fresh process with 5 warmup and 20
measured complete updates; the launch is the sample unit. 8 launches per
variant. Why 8: in the pilot the launch-to-launch spread of the update time was
at most 1.23%, so 8 launches give a half-width of about 1% (target 5%); peak
memory varied by 5 MiB (0.03%). Variants inside a session are shuffled per
repeat, so GPU drift does not favour a policy.

| Stage | T | Variants | Launches | About |
|---|---|---|---|---|
| `t6_main` | 6 | off, unroll, internal, selective, unroll+internal, unroll+selective, unroll@k1..k5 | 88 | 5.5 h |
| `t2_main` | 2 | the 6 policies, unroll@k1 | 56 | 1.6 h |
| `t1_main` | 1 | the 6 policies | 48 | 0.8 h |
| `t6_compile` | 6 | off, unroll, unroll+internal, each also with `--compile_layers` | 48 | 3.5 h |
| `roofline` | - | 5 probe launches | 5 | minutes |
| `work`, `profile` | 1 | one counted update; per-region profile and kernel table | 1 | minutes |

Estimated from the pilot launch durations (T=6: 143 to 309 s; T=2: 71 to 128 s).
Total about 12 GPU hours; the stages are ordered by value, so stopping early
still leaves a usable, smaller study. `unroll@kN` means "checkpoint only the
first N forecast steps" (`--ckpt_unroll_steps N`); the runner audits it exactly
(N checkpoint blocks, layer executions N times 21 more than a plain pass).

## For Hatim: how to run it

```bash
cd ~/njord-dphpc && git switch main && git pull           # reference workload
cd external/njord && git fetch origin && git switch nils && git pull --ff-only
module load slurm/slurm/23.02.7
```

1. **Quick check first (a few minutes).** The GPU tools were written without
   access to a GPU or torch, so run their self-tests before spending hours:
   ```bash
   STAGES="selftest env preflight roofline work" sbatch benchmarks/piora_pareto.sbatch
   ```
   If `selftest` or `work` fails, send back `slurm-ckpt-pareto-<job>.out`.
2. **See the plan without a GPU:** `DRY_RUN=1 bash benchmarks/piora_pareto.sbatch`
3. **The study:** `sbatch benchmarks/piora_pareto.sbatch`. The job limit is 6 h.
   **Submit the same command again** until it prints `ALL STAGES DONE`.
   Finished launches are never repeated; an interrupted launch is kept as
   `<run>.attempt-1` and run again. Do not change `LAUNCHES` between
   submissions (the runner and the job script both refuse).
4. Send back the printed `ckpt_pareto_<timestamp>.tar.gz` (allocator snapshots
   and files over 50 MB are left out and listed in `excluded_from_tarball.txt`).

Notes. A launch that fails or fails its audit is **kept for review** and not
retried automatically (retrying until it succeeds would bias the result); look
at its `train.log`, and if it was an infrastructure problem (node hiccup,
killed process) resubmit with `RETRY_FAILED=1 sbatch benchmarks/piora_pareto.sbatch`;
the old attempt stays on disk as `<run>.attempt-N`. Out-of-memory launches are
final: they are a result.
Do not run other work on the GPU during the study; the `env` stage records
other processes and clocks.

## After the data: tables and plot

```bash
python benchmarks/pareto_collect.py --root <unpacked ckpt_pareto folder> --output_dir collected
```

| File | Content |
|---|---|
| `pareto_points.csv` | per (T, variant): mean time and peak memory with 95% CIs, min/max over launches, spread, drift, `frontier_eager` / `frontier_all` (`non_dominated`, `dominated`, `dominated_means_only`) and who dominates |
| `pareto_ratios.csv` | time and memory ratio vs `off`, paired inside each session, with CIs |
| `roofline_ceilings.json` | measured peak GB/s and TFLOP/s per kernel, median over launches with CI, plus the best block |
| `roofline_bounds.json` | for forward/backward/optimizer: counted work, lower-bound time at each measured bandwidth, how far the measured time is from it |
| `collect_report.txt` | missing, short, failed or imprecise points |

**Drawing the plot** (`pareto_plot.py`, tested on CPU data and on the 2026-11
pilot numbers, not yet on the full study):

```bash
python benchmarks/pareto_plot.py --points collected/pareto_points.csv \
    --out_dir plots --table
```

Writes `pareto.png`, `pareto.pdf` (vector, for the report) and, with
`--table`, `pareto_table.csv` with the numbers behind every point (absolute
values, launches, intervals). What it follows from the course advice:

- one panel per rollout length T; both axes labelled with units (GiB, ms);
- 95% interval bars on both axes (memory bars are tiny; the caption says the
  interval is over launches, with the launch count);
- every point labelled directly, and its role is also in the marker, not only
  the colour: filled blue = on the frontier, hollow blue = tie (better on the
  means but intervals overlap), grey = dominated with separated intervals;
- the frontier is a staircase (best time for a given memory budget) through
  the non-dominated variants only; the only other line is the dashed partial
  unroll path `off -> unroll@k5 ... k1 -> unroll`, where interpolation by k
  is meaningful;
- variants that ran out of memory are listed in the panel, not dropped; the
  GPU capacity line (`--capacity_gib`, default 80) appears when a point comes
  close to it.

Not drawn yet: the roofline panel with the measured ceilings and bounds
(`roofline_ceilings.json`, `roofline_bounds.json`) and the paired-ratio table
(`pareto_ratios.csv`); both are still to be plotted once real data exists.

## Limits

- One GPU type (A100 80 GB), 1 degree grid, width 1024. The 0.25 degree
  production run may have a different split between forward and backward.
- Intervals from 8 launches are approximate (percentile bootstrap); skew and
  drift are reported so they can be judged. Launches within a session are
  sequential on one GPU, which is not full independence.
- `forward_work.py` counts operations PyTorch dispatches in eager mode; it
  cannot see inside compiled kernels, so the work count uses the eager model.
  Its byte figure is an estimate (every input read and output written once;
  gather/scatter rows counted by what they touch).
- `t6_compile` repeats `off`, `unroll` and `unroll+internal` as references in
  the same session so ratios stay paired; the collector pools them with the
  `t6_main` launches for the point estimate and keeps the per-session means in
  `session_means_ms` for a reproducibility check.
- Nothing here changes model code. Validated on a CPU-only machine: the
  runner (variants, audit, resume), the design, the collector and the
  classification and arithmetic of the two GPU tools. **Not executed:** the
  torch dispatch counter and the microbenchmarks (their `--selftest` is for
  the first quick run), and any real GPU launch of the new variants.

## Results of the final study (Piora, 20 to 21 December 2026)

In `results/piora_2026-12-21_final/` (README with plots, tables and the problems
met). 432 + 63 launches, 368 completed; every variant is present with all its
launches; the design hashes equal the committed ones. All 127 failed launches
are `--compile_layers` with a checkpointing policy (`CheckpointError`); only
`off+compile` works, so the plot has no compiled checkpointing point. Spot
check: 40 points recomputed from the raw step CSVs match `pareto_points.csv`.
Open points (plot layout, precision, drift) are in `ROADMAP.md`.

The cause of these failures was found and fixed on 24 December (`POLICIES.md`,
`--compile_layers`); the compiled launches were not repeated.

## Final study (2026-12-19): non-deterministic, all policies, compile, 0.25 degree

The first study ran with deterministic algorithms forced on (about 4x slower
updates) and without the latent policies or working compile variants. Two
further designs live in `pareto_design.py`; `piora_pareto.sbatch` selects one
with `STUDY`. The first study (`STUDY=pareto`, default) and its design hash are
unchanged.

**Data choice.** 1 degree at width 1024 is the main study because `off` at T=6
(about 72 GiB on the A100 80 GB) only fits there; 0.25 degree at width 256 is a
small add-on that shows which policies make that grid fit at all (memory per
step is roughly 4x the 1 degree/1024 case, an estimate; `off` is expected to
run out of memory beyond T=1).

| `STUDY` | data / model | settings | stages | variants | launches |
|---|---|---|---|---|---|
| `nondet` (final) | 1 degree, width 1024 | `--non_deterministic` | `t6_nd`, `t2_nd`, `t1_nd` | 24 / 17 / 13 | 8 each = 432 |
| `q025` (add-on) | 0.25 degree, width 256 | `--scale 0p25 --non_deterministic` | `t1_q`, `t2_q` | 11 / 10 | 3 each = 63 |

**What `nondet` measures** (each stage is one session, eager and compiled
variants shuffled together, so every compile/eager ratio is paired):

| | T=6 | T=2 | T=1 |
|---|---|---|---|
| all 9 policies: off, unroll, internal, selective, unroll+internal, unroll+selective, latent, latent+internal, latent+selective | yes | yes | yes |
| partial step checkpointing | unroll@k1..k5, latent@k1,k3,k5 | unroll@k1, latent@k1 | - |
| `--compile_layers` (only where it works) | off, unroll, unroll@k3, unroll@k5, internal, latent, latent@k5 | off, unroll, unroll@k1, internal, latent, latent@k1 | off, unroll, internal, latent |

Not compiled, because the code refuses them (see `POLICIES.md`): `selective`
and every nested policy (`unroll+internal`, `unroll+selective`,
`latent+internal`, `latent+selective`). `unroll@k(T-1)` (`unroll@k5` at T=6) is
the last-step trick of `LAST_STEP.md`. `q025` has the same kinds of variants
with fewer members (no `unroll+selective`, `latent+selective`, partial T=6).

**Reporting standards** (same as the first study, unchanged code): the launch
is the sample unit (fresh process, 5 warmup + 20 measured updates, 8 launches,
3 at 0.25 degree); 95% bootstrap intervals over launches; variants shuffled
inside every repeat; out-of-memory and failed launches stay in the tables;
environment, clocks and commit recorded; design hash fixed before the run.
Not repeated here: roofline, forward-work and profile stages (they are in the
first study; the data are 1 degree width 1024 and do not depend on
determinism). Everything is compared only inside one study and one mode:
non-deterministic numbers are not comparable with the deterministic first
study, and compile is only compared with eager from the same session.

**Time.** About 10 to 14 GPU hours for `nondet`, an estimate: launches of
this mode have not been timed on the A100 (the deterministic pilot took 143 to
309 s at T=6, and non-deterministic updates are about 2.7x faster, compiling
adds one to two minutes per compiled launch). The job limit is 6 h, so expect
two or three submissions of the same command. `q025` launch times are unknown.

- `--non_deterministic` is a `train_model.py` switch; without it nothing
  changes (the Trainer still gets `deterministic=True`). The runner leaves the
  flag out of the reference check and says so.
- `--scale 0p25` (runner option) uses `analysis_ocean.yaml`, graph
  `global_cluster_analysis`, width 256 with grid/mesh 128 and edge 32, 6
  processor layers and latent dimension = width: the model of the team's 0.25
  degree training jobs (`experiments/results/2026-11-24-second-phase-0p25`),
  not the 1 degree reference. There is no shared reference for it, so the
  reference check is skipped. Data folder: `DATA_0P25`
  (default `/scratch/hatim1709/njord/data_0p25`, needs `configs/`).
- If `preflight` finds that `torch.compile` is unavailable, the compiled
  variants are left out and the collector lists them as missing.
- Not verified from here (no GPU, no 0.25 degree data in this sandbox): that
  the graph name resolves under the data folder, that one step fits one A100,
  and how long a launch takes at 0.25 degree. Out-of-memory launches are
  recorded as results. Checked on CPU: the design, the plan (`DRY_RUN=1`), the
  variant parsing and the unit tests; no real launch of these variants has run.

**Instructions for Hatim** (Piora). The follow-up studies start with a
**smoke test** so that a broken variant is found in about two hours, not after
ten: `env` (hardware, disk), `preflight` (code, GPU, data, `torch.compile`,
free disk, `--no_checkpoints` known), then `smoke` (every variant of the study
once with 5 measured updates, then `pareto_collect` and `pareto_plot` on that
data). The expensive stages only start if all of that passes.

1. Free the disk first (see "Disk space" below). Needed: at least 30 GiB free
   on `/scratch/hatim1709`; the study itself writes less than 1 GB.
2. Get the code and look at the plan (no GPU needed):
   ```bash
   cd ~/njord-dphpc/external/njord && git fetch origin && git switch nils && git pull --ff-only
   git log --oneline -1          # must show the commit named in the message
   module load slurm/slurm/23.02.7
   DRY_RUN=1 STUDY=nondet bash benchmarks/piora_pareto.sbatch | head -40
   ```
3. Preflight and smoke test, one job, the default stage list does this and
   then goes on to the real stages when it passes:
   ```bash
   STUDY=nondet sbatch benchmarks/piora_pareto.sbatch
   ```
   To stop after the smoke test and look first (recommended the first time):
   `STUDY=nondet STAGES="env preflight smoke" sbatch benchmarks/piora_pareto.sbatch`.
   Read the end of the job output: `SMOKE TEST PASSED` and the line
   `Estimated GPU time of the full nondet study`. If it says `FAILED`, send
   `ckpt_nondet*/smoke_verdict.txt` and the folder `smoke/` back; nothing
   expensive has run. Out-of-memory variants are listed as `OOM` (results,
   not errors; at 1 degree width 1024 `off` at T=6 should fit).
4. Real measurement: submit the same command again until the output ends with
   `ALL STAGES DONE` (6 h limit per job, about 10 to 14 h in total, resumable;
   do not change `LAUNCHES`). The smoke test is not repeated once it passed.
5. Add-on at 0.25 degree, after the main study:
   ```bash
   STUDY=q025 STAGES="env preflight smoke" sbatch benchmarks/piora_pareto.sbatch
   STUDY=q025 sbatch benchmarks/piora_pareto.sbatch   # then t1_q, t2_q, collect
   ```
6. Send back `ckpt_nondet_<timestamp>.tar.gz` and `ckpt_q025_<timestamp>.tar.gz`
   (small, see "what is stored").

If the old study is still running on Piora, tell Hatim to leave `t6_compile`
out of its `STAGES`. If `STUDY=nondet` or `q025` was started with an earlier
design (18 December), the job refuses (design differs): use a new `OUT=...`.

**What the smoke test checks** (`stage_smoke` in `piora_pareto.sbatch`,
verdict by `smoke_verdict.py`): (1) no `*.ckpt` file appeared in
`saved_models/`; (2) every variant of every stage of the design ran, completed,
passed the audit of the event counters (so the checkpointing policy really did
what its name says, and compiled layers really were compiled) and has a loss
within 1e-2 of `off` (warning) or 1e-1 (failure); (3) `pareto_collect.py` and
`pareto_plot.py` run on the smoke data, so the final tables and plot cannot
fail at the end. It also estimates the GPU time of the full study from the
measured launch times. A bug found while preparing this: `pareto_collect`
compared a follow-up study against the design of the first one, so its
"MISSING/SHORT" report was wrong; it now uses the chosen `--study`.

## Repeat with working compiled checkpointing (2026-12-24)

`STUDY=nondet_fixed` (8 launches per variant, 54 variants, 432 launches) and
`STUDY=q025_fixed` (3 launches, 23 variants, 69 launches) repeat the final study
with the fix of `--compile_layers` (`POLICIES.md`). Everything is repeated, not
only the 127 failed launches: the fix also changes how `off+compile` runs, and
compiled variants are only compared with eager ones of the same session. Added
are only `off` and `internal` compiled at T=2 of the 0.25 degree study. The
`selective` and the nested policies stay eager. Each stage runs as its own job with its own `WORKDIR` and `OUT`.

Expected, written before the first launch:

- all launches complete, apart from out-of-memory results;
- every compiled variant is faster than its eager twin (time ratio 0.75 to 0.88)
  and needs 5 to 15 % less memory;
- eager variants reproduce the first run within 3 % in time and 0.1 GiB.

Rule: a compiled variant replaces its eager twin in the recommendation if the 95 %
interval of its time is below that of the twin and its peak memory is not higher.

Changed after the smoke test, before the first launch of the study: the design
also had compiled `unroll+internal` and `latent+internal`, with the expectation
that `latent+internal` becomes the lowest-memory point at every T. The smoke test
showed that their memory grows with every update on one GPU (T=2: 44 GiB instead of
9; T=6: out of memory in the 5th update), so they were removed and are refused
there again (`POLICIES.md`).

**Add-on for the compiled nested policies (2026-12-25).** `STUDY=nondet_nested` (T=6, 2,
1; 6 variants, 8 launches, 144 launches) and `STUDY=q025_nested` (T=1, 2; 3 launches, 36
launches), with the fix of the memory growth: `unroll+internal` and `latent+internal`,
eager and compiled, with `off` and `internal+compile` as a connection to the study above.
Expected: compiled nested policies take 0.6 to 0.8 times the time of their eager twins
and 10 to 25 % less memory, with a constant peak over the 25 updates. This is after a
check with one launch each (job 113359: 0.71 and 0.61 times the time at T=6 and at 0.25
degree), so it is a confirmation, not a blind prediction.

The study above runs without the fix of the memory growth, which also changes the call
of the simple compiled policies (a view instead of the tensor). In 3 alternating pairs at
T=2 the fixed version took 3 % longer (`internal` 458 against 444 ms, `latent` 514 against
501 ms), within the spread between launches of up to 10 %.

**Result (2026-12-25): `results/piora_2026-12-24_compiled/README.md`.** All 501 + 180
launches completed. The rule holds for all 35 compiled points. Two expectations were
wrong: compiling saves more than expected (time ratio 0.63 to 0.80), and the eager times
at T=1 and T=2 are up to 10 % below the first run.

## Disk space and what is stored (2026-12-21)

**What went wrong.** Each launch runs `train_model`, which by default writes
`saved_models/<run name>/last.ckpt` (weights plus the two AdamW buffers, about
1.7 GB at width 1024: 144 M parameters, 576 MB in fp32, an estimate) under the
work folder (`WORKDIR`). The benchmark runner neither switched it off nor
deleted it, so 432 launches would have written about 700 GB, and the disk of
Piora ran out after about 100 GB. The mistake is ours: the design counted time
and GPU memory, not disk.

**What a launch keeps now.** Only what the Pareto plots, the audit and the
metadata need:

| Kept | Why |
|---|---|
| `launches.csv`, `summary.*`, `manifest.json`, `pareto_design.json` | one row per launch (time, peak memory, counters, audit result), the plan and its hash |
| per launch `step-measurements-*.csv` | the 25 measured updates (time, allocated/reserved memory, event counters) |
| per launch `command.txt` | exact command, i.e. the settings |
| `env/`, `run_info.txt`, `preflight.txt` | hardware, software, clocks, commit |
| `train.log` of launches that failed, ran out of memory, timed out or failed the audit | to see why; also a launch folder `*.attempt-N` |

Deleted: no checkpoint is written at all (`train_model --no_checkpoints`,
always passed by the runner, default of `train_model` unchanged); the logger's
offline run folder goes to `<launch>/scratch` (via `WANDB_DIR`) and is removed
when the process ends; `train.log` of a launch that passed its audit is deleted
and `log_removed.txt` says so (`--keep_logs` keeps them; the compile check
uses it). The runner also stops cleanly, with exit code 3 and a `DISK:` line,
when the disk of `WORKDIR` or of the session folder has less than
`--min_free_gib` (default 30) GiB free; finished launches are kept and the same
command resumes. The `env` stage records `df`; the job summary prints the size
of the results folder and the free space.

**Clean-up of the leftovers on Piora** (check before deleting: the folder may
also hold the team's own training runs):

```bash
cd /scratch/hatim1709/njord
du -sh saved_models wandb 2>/dev/null
# benchmark runs: train-graph_efm-3x1024-<month_day_hour>-<id> (1 degree),
# train-graph_efm-6x256-... (0.25 degree); list first, newest first
ls -ldt --time-style=long-iso saved_models/train-graph_efm-3x1024-* | head -20
# only those created since the study started (set the date), after reading the list
find saved_models -maxdepth 1 -name 'train-graph_efm-3x1024-*' -newermt 'YYYY-MM-DD' -print
# if the list is only benchmark runs, repeat with: -exec rm -rf {} +
```

Launches that finished before the fix are still valid (the file did not affect
the measurement); resubmit the same command and finished launches are not
repeated. The compile caches (`/tmp/torchinductor_$USER`, `~/.triton`) can also
be large: check them with `du -sh` if space stays short. Not verified from here:
no real launch with `--no_checkpoints` has run (no torch in the sandbox).
