# Checkpointing work: status and roadmap

Status as of 2026-12-07. "Verified" means run on CPU in tests; GPU results are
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

- [ ] Final benchmarking with Hatim on Piora (reference workload):
  - partial unroll: T=6, `unroll` with K=3, predicted about 40.7 GiB and
    1.4x time; a K sweep at T=4
  - `--compile_layers` at d=1024 and together with `unroll`
  - GPU operation profile (`KERNELS_ONLY=1`): why is forward about 3.5x slower
    than backward? (no GPU events were recorded on the student cluster)
- [ ] Split the step at the latent (two checkpoint blocks): predicted lower
      peak at unchanged time; not implemented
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
