# Checkpointing work: status and roadmap

Status as of 2026-12-16 (updated after the Pareto study and the first latent run). "Verified" means run on CPU in tests; GPU results are
in RESULTS.md (A100) and REPORT_2026-11-26.md (student cluster). Branch `nils`,
on top of the pinned commit `288164d`.

## Done

- [x] `a09c656` (Hatim) step timing and GPU memory written to a CSV
- [x] `2614837` `--ckpt_policy`: `auto`, `off`, `unroll`, `internal`,
      `unroll+internal`; outputs and gradients identical (CPU tests)
- [x] `e8fe696` event counters + benchmark runner (audit that each policy really
      recomputed, bootstrap intervals)
- [x] `eae063d` selective checkpointing (SAC): `selective`, `unroll+selective`
- [x] `ee391c9`, `877b876` reference-workload check, `preflight.py`, one-job
      Piora script
- [x] Steps 1-3 run on Piora by Hatim (job 87918): policies at T=2/4/6 -> RESULTS.md
- [x] `3b7ec62`, `d1a7b05` `torch.compile` fixes: system gcc on Piora; `num_rec`
      as Python int removes the graph breaks
- [x] `9b69943` `--ckpt_unroll_steps K` + `plan_unroll_steps.py` (CPU-tested only)
- [x] Step profiler (`--profile_dir`), analysis scripts, student-cluster job
      script; profile at width 512 -> REPORT_2026-11-26.md
- [x] `--compile_layers`: -8..9% time, -8..12% memory, same policy ranking
- [x] Nested `unroll+selective` growth explained (kept matmul outputs live in
      the checkpoint cache) and covered by a test
- [x] Decision: no per-region/per-layer planner for one GPU (the cost per GiB
      stored is about equal everywhere, so keeping regions is the same straight
      line as partial unroll); `unroll` is near-optimal (refined by the Pareto study, see
      PARETO.md "Outcome")

## Done in December

- [x] Pareto study (Piora, 2026-12-15, `results/piora_2026-12-15_pareto/`; plot
      script `pareto_plot.py`): 240 launches. Results in `POLICIES.md`.
      Partial unroll measured at T=6 (prediction for K=3 within 0.15%);
      skipping the last step is free and faster (`LAST_STEP.md`).
- [x] Latent split implemented (`latent`, `latent+internal`,
      `latent+selective`) and first GPU run on the student cluster
      (`results/student_cluster_2026-12-16_latent/`): audit ok, -11% memory
      vs `unroll` for +1% time at width 512, T=2.

## Open

- [ ] Re-run the key variants with deterministic mode off (it is hard-coded
      on in `train_model.py`; all A100 numbers are with it on, about 4x slower
      updates). Check whether the frontier changes.
- [ ] `latent` and `latent+internal` on the A100 with the Pareto design
      (8 launches, T=2 and T=6); `tests/test_latent_split.py` on a machine
      with torch and the 1 degree data.
- [ ] `--compile_layers` with checkpointing fails (`CheckpointError`: 750 vs
      585 tensors saved); fix or document. `off+compile` works (0.934x time).
- [ ] Roofline: the measured backward (143 ms) is below the computed bound
      (337 ms), and backward is 4x faster than forward; check with a GPU
      operation profile (`KERNELS_ONLY=1`) and deterministic mode off.
- [ ] Decide whether `unroll` (or `auto`) should skip the last step by default.
- [ ] Fewer fp32 casts (32% of saved memory is fp32): check accuracy impact
- [ ] Whole-model `torch.compile` (with a memory budget): untested
- [ ] Multi-GPU: recompute vs. storing halo data on a partitioned mesh;
      per-GPU memory budget (see PLANNER.md; only then does a planner pay off)
- [ ] 0.25 degree: does one step fit at all (T=1, `off` and `internal`)?

## Next, in order (2026-12-16)

1. One Piora job (Hatim): the key variants with deterministic mode off, plus
   `latent` and `latent+internal` at T=2 and T=6 with 8 launches.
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
3. 0.25 degree: does one step fit at all (T=1, `off` and `internal`)?
4. Report: Pareto plot (`pareto_plot.py`), `POLICIES.md` as the base for the
   policy section, `LAST_STEP.md` for the last-step argument.
