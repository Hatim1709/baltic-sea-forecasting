# Checkpointing study: tools and results

Gradient checkpointing for Njord (GraphEFM): which policy gives the best
memory/time trade-off, and is more effort than plain `unroll` worth it?

**Read first:** `POLICIES.md` (every policy in one page: idea and main
results), `LAST_STEP.md` (why the last forecast step needs no checkpoint),
then `PROFILING.md` (profiling).
`PARETO.md` describes how the studies were designed and run. `ROADMAP.md`
lists what is open. The results to quote are in
`results/piora_2026-12-24_compiled/`.

## Policies (`--ckpt_policy`, `neural_lam/checkpointing.py`)

| policy | what is recomputed in backward |
|---|---|
| `off` | nothing |
| `unroll` | each whole forecast step |
| `internal` | each GNN layer |
| `selective` | each GNN layer, matrix products kept (PyTorch SAC) |
| `latent` | each forecast step in two blocks, cut at the latent variable (GraphEFM only) |
| `unroll+internal`, `unroll+selective`, `latent+internal`, `latent+selective` | the step-level policy with the layer policy nested inside |
| `auto` (default) | `unroll` if more than one step is trained, else `off` |

`--ckpt_unroll_steps K` limits `unroll` or `latent` to the first K steps
(partial unroll, label `@kK`). `--compile_layers` compiles the GNN layers and
works with every policy except the `selective` ones.

The benchmark runner accepts variant labels such as `unroll@k3+compile`. It
audits every launch with exact event counters, and `--session_dir DIR` makes a
session resumable: finished launches are never repeated.

## Tools

| file | purpose |
|---|---|
| `run_ckpt_policy_benchmark.py` | policy benchmark: fresh process per launch, audit by event counters, bootstrap intervals. Refuses a workload that differs from `experiments/reference_workload.py` |
| `preflight.py` | checks code, GPU, data, reference file, disk, `torch.compile` |
| `pareto_design.py`, `piora_pareto.sbatch` | designs of all Pareto studies and one resumable Slurm job for them (`STUDY=...`, see `PARETO.md`) |
| `smoke_verdict.py` | verdict of the smoke test that runs before the long stages |
| `pareto_collect.py`, `pareto_plot.py` | launches to tables (means, 95% intervals, Pareto status, paired ratios), tables to the plot |
| `plan_unroll_steps.py` | K for a memory budget (linear model) |
| `profile_peak.py`, `dinfk_profile_peak.sbatch` | profile one update of `off` (1 step) and `unroll` (2 steps) on one GPU, with the student-cluster job |
| `analyze_profile.py`, `analyze_snapshot.py` | read the profile: phase peaks, memory and time per region, what was alive at the peak |
| `op_memory_run.py`, `op_memory.sbatch`, `op_memory_plot.py` | memory after every operation of one update, one panel per policy (`train_model.py --trace_op_memory`) |
| `compile_ckpt_check.sbatch`, `compile_ckpt_verdict.py` | check on one GPU which policies work with `--compile_layers` |
| `roofline_probe.py`, `forward_work.py` | peak bandwidth and compute of the GPU, FLOPs and bytes of one update. The resulting bound was not usable (`ROADMAP.md`) |

## Results (`results/`)

| folder | what | use |
|---|---|---|
| `piora_2026-12-24_compiled/` | A100, all policies, eager and compiled, 1° and 0.25°, 681 launches | **current, quote this** |
| `piora_2026-12-21_final/` | the same study before the compile fix, 127 compiled launches failed | history |
| `piora_2026-12-15_pareto/` | first Pareto study, deterministic mode | history, updates were 2.7 to 4 times slower |
| `piora_2026-11-20/` | first A100 run, deterministic mode | history |
| `student_cluster_2026-12-19_op_memory/` | memory per operation, 5 launches per policy | figure of the memory curve |
| `student_cluster_2026-11-26/`, `student_cluster_2026-11-27/` | profiles behind `PROFILING.md` | shares and ratios only |
| `student_cluster_2026-12-16_latent/`, `student_cluster_2026-12-18_compile/` | quick checks, 1 to 2 launches | pass or fail only |

## Run it

**Piora:** follow `PARETO.md`. By hand, without the job script:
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
per-operation table. It recorded no GPU events on the student cluster, so run
it on Piora. Environment: torch 2.8.0 (cu128, needed for the RTX 5060 Ti),
`torch-geometric==2.3.1`, `pytorch-lightning>=2.6`, `dataclass-wizard<0.31`.

**Tests** (CPU, `test_compile_layers.py` needs g++):

```bash
python -m pytest --noconftest -q tests/test_checkpoint_policy.py \
    tests/test_ckpt_benchmark.py tests/test_compile_layers.py \
    tests/test_latent_split.py tests/test_layer_checkpointing.py \
    tests/test_op_memory.py tests/test_op_memory_plot.py \
    tests/test_pareto_plot.py tests/test_pareto_tools.py \
    tests/test_pareto_variants.py tests/test_profiling.py tests/test_smoke.py
```
Some tests skip themselves without a GPU or without the 1° sample data. Read
"skipped" as "not checked".

## Notes

* Time ratios are ratios of mean update time over matched repeats, with a 95%
  bootstrap interval over launches. Memory is the peak `allocated` value.
* `max_rel_loss_diff_vs_off` compares each launch's loss with `off` from the
  same repeat (same seed). Small GPU differences are normal. Launches marked
  `audit_failed` must not be used. Out-of-memory launches are kept as `oom`.
* Profiles of `unroll` hide the saved tensors inside checkpoint blocks, so the
  per-region memory table is only valid for `--ckpt_policy off`.
* Python 3.9 compatible (Piora): no newer syntax in these files.
