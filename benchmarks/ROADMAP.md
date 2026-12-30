# Checkpointing work: status and roadmap

> **What changed with the final version (30 December 2026).** The three
> `selective` policies were removed from `train_model`: none of them was on the
> memory/time frontier of the final study. The default is `--ckpt_policy auto`, which
> picks the fastest policy that fits into the GPU's memory
> (`docs/graph_parallel.md`, "Checkpoint policy `auto`"). Compiled layers are on
> and deterministic mode is off by default. The text below describes the studies
> as they were run; the branch `global-model` has the code to repeat them.

Status as of 2026-12-16 (updated after the Pareto study and the first latent run). "Verified" means run on CPU in tests; GPU results are
in POLICIES.md (A100) and PROFILING.md (student cluster). Branch `nils`,
on top of the pinned commit `288164d`.

## Done

- [x] Policies `off`, `unroll`, `internal`, `selective`, `unroll+internal`,
      `unroll+selective` (`--ckpt_policy`), partial unroll (`--ckpt_unroll_steps`,
      `plan_unroll_steps.py`), `--compile_layers`; outputs and gradients
      identical in CPU tests; benchmark runner with audit and bootstrap intervals.
- [x] First A100 study (Hatim, 2026-11-20), student-cluster profile (2026-11-26/27):
      `POLICIES.md` (Background), `PROFILING.md`.
- [x] Decision: no per-region/per-layer planner for one GPU (cost per GiB
      stored is about equal everywhere); `unroll` near-optimal.
- [x] Pareto study (Piora, 2026-12-15, `results/piora_2026-12-15_pareto/`;
      `pareto_plot.py`): 240 launches, results in `POLICIES.md`. Partial unroll
      measured at T=6 (K=3 within 0.15%); skipping the last step is free and
      faster (`LAST_STEP.md`).
- [x] Latent split (`latent`, `latent+internal`, `latent+selective`) and first
      GPU run on the student cluster (`results/student_cluster_2026-12-16_latent/`):
      audit ok, -11% memory vs `unroll` for +1% time at width 512, T=2.

## Open

- [x] Follow-up studies run on Piora (A100, 20 to 21 December):
      `results/piora_2026-12-21_final/` (`nondet`: 432 launches, 320 completed;
      `q025`: 63 launches, 48 completed). Design hashes match the committed
      design; 40 points recomputed from the raw CSVs agree with the collected
      table. All missing results are compile + checkpointing (below).
      `tests/test_latent_split.py` still needs a machine with torch.
- [x] `--compile_layers` with checkpointing: failed on the A100 (torch 2.6) for
      every checkpointing policy in the final study (`CheckpointError`, 127
      launches). Cause: `torch.compile`'s graph splitting inside DDP; fixed on
      24 December, see `POLICIES.md`. Selective policies stay refused.
- [x] Repeat the final study with the fix: 681 launches, all completed
      (`results/piora_2026-12-24_compiled/`). Every compiled variant is faster
      than its eager twin and needs less memory.
- [ ] Compiled checkpointing with torch 2.8 (not tested with the fixes).
- [ ] Small follow-ups from the final study: three points
      miss the 5% precision target (T=1 `latent`, T=1 `unroll+selective`, T=2
      `latent+selective`); drift of up to 13% between first and second half
      of the launches for some points (`collect_report.txt`), probably other
      jobs on the node; the smoke test of `f13adce` was not used (the job ran
      with `1527d0d` before it existed).
- [ ] Roofline: the measured backward (143 ms) is below the computed bound
      (337 ms), and backward is 4x faster than forward; check with a GPU
      operation profile (`KERNELS_ONLY=1`) and deterministic mode off.
- [ ] Decide whether `unroll` (or `auto`) should skip the last step by default.
- [ ] Fewer fp32 casts (32% of saved memory is fp32): check accuracy impact
- [ ] Whole-model `torch.compile` (with a memory budget): untested
- [ ] Multi-GPU: recompute vs. storing halo data on a partitioned mesh;
      per-GPU memory budget (see "Planner idea" below; only then does a planner pay off)
- [ ] 0.25 degree: does one step fit at all (T=1, `off` and `internal`)?

## Next, in order (2026-12-16)

1. Single-GPU data is complete (see "Open"): next the report figure from
   `results/piora_2026-12-21_final/*/collected/pareto_points.csv`.
2. Multi-GPU (graph-parallel code on `global-model`, PR #2 and later):
   - Merging `global-model` into `nils` conflicts only in `train_model.py`
     (trial merge, 2026-12-15); `graph_efm.py` merges, but the latent split
     needs a re-test afterwards.
   - The runner currently does one forecast step, float32, without
     checkpointing (it refuses `ar_steps_train != 1` and checkpointing).
   - Replaying a checkpointed block repeats its halo exchanges (all policies
     recompute every layer once, so the extra communication is about one
     forward's worth for any of them); the CPU tests already run a real
     autoregressive checkpoint with 1 to 4 ranks. Storing the received halo
     instead of replaying it is only worth building if profiling shows the
     replayed communication is a large share of the time.
   - First step: run the existing sharded runner at T=1 on 2 to 4 GPUs and
     record per-GPU peak memory and halo sizes. At 0.25 degree one step's
     activations are probably about 16x larger (extrapolation), so even
     `internal` cannot fit it on one 80 GB GPU; sharding is what makes it fit.
3. 0.25 degree: answered by the final study: one step fits on an A100 for
   every policy (`off` 32.9 GiB), `off` also fits at T=2 (61.5 GiB).
4. Report: Pareto plot (`pareto_plot.py`), `POLICIES.md` as the base for the
   policy section, `LAST_STEP.md` for the last-step argument.

## Planner idea (not implemented; only relevant for a partitioned mesh)

On one GPU the profile shows no gain over partial unroll (every GNN layer
costs about 140-165 ms of recompute per GiB it stores, `PROFILING.md`). It
could pay off on a partitioned mesh, where each GPU has its own memory budget,
subgraph sizes and halo data, which changes the recompute-vs-store trade-off.

- Goal: pick a policy per GNN layer (`keep` | `selective` | `recompute`) and
  the number of checkpointed steps K so each GPU fits its memory with minimal
  recomputation. Today the policy is global (`--ckpt_policy`) plus
  `--ckpt_unroll_steps`.
- Inputs: memory per GPU and margin; per GPU local node/edge counts of every
  graph level and halo sizes; widths, layers, T, precision.
- Cost model: per layer, saved memory m_i and recompute time t_i per option;
  peak = fixed + kept m_i + largest recomputed block; minimize sum t_i subject
  to peak <= budget (greedy by MiB saved per ms, as in the Jane Street
  approach). First version: `plan_unroll_steps.py` (step level only).
- Hook points: `ARModel.update_checkpointing`,
  `checkpointing.set_internal_checkpointing` (needs a per-layer mapping),
  `ARModel.unroll_ckpt_func(..., step=i)`.
- Open: store halo features (memory) or recompute them (repeats
  communication)? Does 1.8x hold at 0.25 degree and on MI250X?
