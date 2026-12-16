# Checkpointing work: status and roadmap

Status as of 2026-12-13. "Verified" means run on CPU in tests; GPU results are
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
      line as partial unroll); `unroll` is near-optimal

## In preparation

- [ ] Pareto study (`PARETO.md`): scripts, design and tests are written
      (variants in the runner, resumable sessions, roofline probe, work
      counter, collector). Needs Hatim's GPU run (about 12 h in stages,
      start with the quick check in `PARETO.md`), then the plot.
      CPU tests only; the two GPU tools are untested on a GPU.

## Open

- [ ] (covered by the Pareto study, stages `t6_main`, `t6_compile`, `profile`)
      partial unroll K=1..5 at T=6 (predicted: K=3 about 40.7 GiB, 1.4x time),
      `--compile_layers` at d=1024 with `off`/`unroll`/`unroll+internal`,
      and the GPU operation profile (`KERNELS_ONLY=1`: why is forward about
      3.5x slower than backward?)
- [ ] Split the step at the latent (two checkpoint blocks): implemented as
      `--ckpt_policy latent|latent+internal|latent+selective` (2026-12-15);
      equality tests written, not yet run (no torch where it was written);
      peak and time not yet measured. Predicted: lower peak than `unroll` at
      about the same time (the embeddings of the static graph are computed in
      both blocks, a small extra cost). Measure with
      `run_ckpt_policy_benchmark.py --policies unroll latent latent@k3 ...`
- [ ] Fewer fp32 casts (32% of saved memory is fp32): check accuracy impact
- [ ] Whole-model `torch.compile` (with a memory budget): untested
- [ ] Multi-GPU: recompute vs. storing halo data on a partitioned mesh;
      per-GPU memory budget (see PLANNER.md; only then does a planner pay off)

## Possible extensions (proposals, not started)

- [ ] Avoid storing the large edge-message input (gather + concat of edge,
      sender, receiver features): fused kernel or chunked edge processing
- [ ] Offload saved activations to CPU memory and overlap the copy with compute
- [ ] CUDA graphs or streams to cut launch overhead of recomputation
- [ ] Larger width / longer rollout / 0.25° grid: where does each policy stop fitting?

## Done / open after the Pareto study (2026-12-16)

- Found: skipping the checkpoint of the last step is free and faster
  (RESULTS.md, "Remark"). `unroll` unchanged; decide whether `auto` or
  `unroll` should do it by default.
- Open: every run used `deterministic=True` (hard-coded in `train_model.py`);
  re-run the key variants without it. `--compile_layers` with checkpointing
  fails (`CheckpointError`). Roofline bound for the backward is below the
  measured time (traffic model overcounts).

## Next, in order (decided 2026-12-13)

1. Hatim runs the quick check, then the Pareto study (PARETO.md).
2. Meanwhile, no GPU needed: plot script tested on pilot and synthetic data;
   fit `peak = S + (T-k)*a` and `time = T*t*(1 + r*k/T)` and compare with the
   measured K sweep (this tests `plan_unroll_steps.py`); write down before the
   data arrive what counts as "unroll is near-optimal".
3. If that holds: check whether a 0.25 degree run fits one GPU at all (one
   launch of `off` and `unroll`, T=1); if it does not, the 0.25 degree
   question belongs to the multi-GPU work.
4. Multi-GPU: read the merged graph-parallel code (PR #2, merged 2026-12-03),
   find out whether `--ckpt_policy` applies there and whether recomputation
   repeats the halo exchange; measure store-halo vs recompute-halo.
