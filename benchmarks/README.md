# Checkpointing study: tools and results

Gradient checkpointing for Njord (GraphEFM): which policy gives the best
memory/time trade-off, and is more effort than plain `unroll` worth it?

> **What changed with the final version (30 December 2026).** The three
> `selective` policies were removed from `train_model`: none of them was on the
> memory/time frontier of the final study. The default is `--ckpt_policy auto`, which
> picks the fastest policy that fits into the GPU's memory
> (`docs/graph_parallel.md`, "Checkpoint policy `auto`"). Compiled layers are on
> and deterministic mode is off by default. The text below describes the studies
> as they were run; the branch `global-model` has the code to repeat them.

**Read first:** `POLICIES.md` (every policy in one page: idea and main
results), `LAST_STEP.md` (why the last forecast step needs no checkpoint),
then `PROFILING.md` (profiling).
`ROADMAP.md` lists what is done and what is open. `PARETO.md` describes the
Pareto study (run 15 to 16 December 2026, results in
`results/piora_2026-12-15_pareto/`).

## Policies (`--ckpt_policy`, `neural_lam/checkpointing.py`)

| policy | what is recomputed in backward | measured (A100, d=1024, T=2..6) |
|---|---|---|
| `off` | nothing | fastest, memory grows 10.7 GiB per step |
| `unroll` | each whole forecast step | 1.81x time, memory flat in T; skipping the last step (`--ckpt_unroll_steps T-1`) is faster at the same memory, see `LAST_STEP.md` |
| `internal` | each GNN layer | 1.79x, +3.6 GiB per step |
| `selective` | per layer, matmul results kept (PyTorch SAC) | 1.76x, +6.2 GiB per step |
| `unroll+internal` | both, nested | memory floor (13 to 14 GiB at T=1, 2, 6) for about 2.5x time |
| `unroll+selective` | both, nested | dominated (2.57x, no lower peak); see POLICIES.md |
| `latent` | each forecast step in two blocks, cut at the latent (encoder, then decoder + prior + KL); GraphEFM only | student cluster, width 512, T=2: -11% memory vs `unroll`, +1% time; A100 run still to do |
| `latent+internal`, `latent+selective` | latent cut with per-layer checkpoints nested | `latent+internal`: -3% memory vs `unroll+internal`; `latent+selective` not measured |
| `auto` (default) | as before our changes (`unroll` if more than one step) | |

The basic switches are therefore `unroll`, `internal`, `selective`, `latent`
and their combinations (`unroll+internal`, `latent+selective`, ...);
`--ckpt_unroll_steps K` (partial unroll, label `@kK`) limits step-level
checkpointing, `unroll` or `latent`, to the first K steps. `latent` replaces
`unroll` (both are step-level), so `unroll+latent` does not exist.

The benchmark runner accepts variant labels: `unroll@k3` (checkpoint only the
first 3 steps, `--ckpt_unroll_steps 3`) and a `+compile` suffix
(`--compile_layers`), e.g. `unroll@k3+compile`. Every launch is audited
(exact counters; compile checked in the log). `--session_dir DIR` makes a
session resumable: finished launches are never repeated.

Extra switches: `--ckpt_unroll_steps K` (checkpoint only the first K forecast
steps; choose K with `plan_unroll_steps.py`), `--compile_layers`
(`torch.compile` of the GNN layers, about 8-9% faster and 8-12% less memory),
`--profile_dir D` with `--profile_batch`, `--profile_snapshot`,
`--profile_kernels` (profile one update, see below).

## Tools

| file | purpose |
|---|---|
| `run_ckpt_policy_benchmark.py` | policy benchmark: fresh process per launch, audit by event counters, bootstrap intervals; refuses a workload that differs from `experiments/reference_workload.py` |
| `preflight.py` | checks code, GPU, data, reference file, `torch.compile` |
| `profile_peak.py`, `dinfk_profile_peak.sbatch` | profile one update of `off` (1 step) and `unroll` (2 steps) on any one GPU; student-cluster job script |
| `analyze_profile.py`, `analyze_snapshot.py` | read the profile: phase peaks, memory and time per region, prediction for keeping regions stored; what was alive at the peak |
| `plan_unroll_steps.py` | K for a memory budget (linear model fitted on the A100 data) |
| `smoke_verdict.py` | verdict of the smoke test (every variant once, short, then collect + plot on that data) that gates the expensive stages of `STUDY=nondet`/`q025` |
| `PARETO.md`, `pareto_design.py`, `piora_pareto.sbatch` | memory/time Pareto study: design, one resumable Slurm job (about 12 GPU hours in stages), instructions for Hatim; `STUDY=nondet` / `STUDY=q025` select the follow-up studies (final study: non-deterministic, all policies, partial unroll, compile variants; 0.25 degree add-on) |
| `op_memory_run.py`, `op_memory.sbatch`, `op_memory_plot.py` (+ `neural_lam/op_memory.py`, `train_model.py --trace_op_memory`) | memory after every operation of one update for off / unroll / internal / unroll+internal / latent (5 launches each), drawn as in the Jane Street article: one panel per policy, an overlay and a peak table. Separate from the Pareto study; GPU only, needs `off` to fit (width 512: T=2 on 16 GiB). Not run on a GPU yet |
| `compile_ckpt_check.sbatch`, `compile_ckpt_verdict.py` | 1 h check on one GPU that `--compile_layers` works with every checkpoint policy; prints PASS/FAIL per launch with reason and fix, and which policies work with compile (`QUICK=1`: about 10 min) |
| `roofline_probe.py`, `forward_work.py` | measured peak bandwidth/compute of the GPU; FLOPs and bytes of one update (roofline); both have `--selftest` |
| `pareto_collect.py` (`--study`) | launches to tables: means with 95% bootstrap intervals, Pareto status, paired ratios, roofline bounds |
| `pareto_plot.py` | the Pareto plot from `pareto_points.csv`: intervals on both axes, frontier, partial-unroll path; instructions in `PARETO.md` |
| `POLICIES.md`, `LAST_STEP.md` | overview of all policies with main results; explanation of the last-step trick |
| `results/` | raw outputs: `piora_2026-11-20/` (Hatim's first A100 run), `piora_2026-12-15_pareto/` (Pareto study), `student_cluster_2026-11-26/`, `student_cluster_2026-11-27/` (profiling), `student_cluster_2026-12-16_latent/` (first run of `latent`) |

CPU tests: `tests/test_checkpoint_policy.py`, `test_ckpt_benchmark.py`,
`test_profiling.py`, `test_compile_layers.py` (the last needs g++),
`test_latent_split.py`, `test_pareto_*.py`.
`--ckpt_unroll_steps` and `plan_unroll_steps.py` were checked on the A100 in
the Pareto study (K=3 at T=6: predicted 40,654 MiB, measured 40,714 MiB).
`tests/test_latent_split.py` (equality of the latent split with the unsplit
step) has not been run yet: it needs torch and the 1° data; the student-cluster
run checked the loss instead.
Python 3.9 compatible (Piora): no newer syntax in these files.

## Run it

**Piora:** follow `PARETO.md` (`piora_pareto.sbatch`). By hand, without the job script:
`run_ckpt_policy_benchmark.py --workdir ... --output_dir ... --width 1024
--steps 2 --launches 6 --measured 20` (`--dry_run` shows the plan).

**ETH student cluster, profiling** (GPUs of 11 to 16 GiB, so width 512):

```bash
export BASE=/scratch/users/$USER REPO=$BASE/baltic-sea-forecasting \
       DATA=$BASE/njord-data VENV=$BASE/venv
hf download deinal/njord-sample-data --repo-type dataset --local-dir $DATA/sample_data
sbatch -A <course tag> $REPO/benchmarks/dinfk_profile_peak.sbatch
EXTRA_ARGS="--compile_layers" sbatch -A <course tag> $REPO/benchmarks/dinfk_profile_peak.sbatch
```
`report.txt` in the output folder has all tables. `KERNELS_ONLY=1` adds a
per-operation table; it recorded no GPU events on the student cluster, so run
it on Piora. Environment: torch 2.8.0 (cu128, needed for the RTX 5060 Ti),
`torch-geometric==2.3.1`, `pytorch-lightning>=2.6`, `dataclass-wizard<0.31`.

## Notes

* Time ratios are ratios of mean update time over matched repeats, with a 95%
  bootstrap interval over launches; memory is the peak `allocated` value.
* `max_rel_loss_diff_vs_off` compares each launch's loss with `off` from the
  same repeat (same seed); small GPU differences are normal. Launches failing
  the audit are marked `audit_failed` and must not be used; out-of-memory
  launches are kept as `oom`.
* Profiles of `unroll` hide the saved tensors inside checkpoint blocks; the
  per-region memory table is only valid for `--ckpt_policy off`.
* The repo `.gitignore` ignores folders called `data`; raw outputs live in
  `results/`.
