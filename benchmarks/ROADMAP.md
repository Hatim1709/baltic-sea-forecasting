# Checkpointing work: status and roadmap

Status as of 2027-01-01. The single-GPU study is complete and everything is
merged into `global-model`. Results are in `POLICIES.md`, the profile is in
`PROFILING.md`.

## Done

- Policies, partial unroll, latent split and `--compile_layers`, with CPU tests
  for equal outputs and gradients.
- Pareto studies on the A100: 15 December (deterministic mode), 20 to 21
  December (deterministic mode off), 24 to 25 December (with working compiled
  checkpointing, 681 of 681 launches completed).
- 0.25 degree: every tested policy fits on one A100 at width 256, up to T=2.
- Several GPUs: every policy gives the values of the serial model, and compiled
  `latent+internal` trains width 3072 on 4 GPUs. The record is in the project
  repo, `experiments/results/2026-12-23-ckpt-policies-0p25/`.
- Storing the received halo instead of sending it again: built as
  `--halo_cache` (`docs/graph_parallel.md`).
- Decision: no planner per layer or region on one GPU. The cost per GiB stored
  is about equal everywhere (`PROFILING.md`).

## Open

- [ ] `auto` still checkpoints the last forecast step on this branch. The
      branch `final/njord` changes that (`LAST_STEP.md`).
- [ ] Compiled checkpointing with torch 2.8: not repeated since the fixes.
- [ ] Roofline: the measured backward (143 ms) is below the computed bound
      (337 ms), so the byte count of `forward_work.py` is too high or the phase
      timer misses work. Do not quote the bound.
- [ ] The phase profile was measured in deterministic mode only. Repeat it with
      deterministic mode off before quoting forward/backward shares.
- [ ] Fewer fp32 casts (32% of the saved memory is fp32): accuracy not checked.
- [ ] Whole-model `torch.compile` with a memory budget: not tried.

## Planner idea (not implemented)

It could pay off on a partitioned mesh, where each GPU has its own memory
budget, subgraph size and halo.

- Goal: a policy per GNN layer and the number of checkpointed steps K, so that
  each GPU fits its memory with the least recomputation.
- Cost model: per layer the saved memory and the recompute time of each option.
  Minimise the total time while the peak stays within the budget, greedy by MiB
  saved per ms, as in the Jane Street approach. `plan_unroll_steps.py` does this
  for whole steps.
- Hook points: `ARModel.update_checkpointing`,
  `checkpointing.set_internal_checkpointing` (needs a mapping per layer),
  `ARModel.unroll_ckpt_func(..., step=i)`.
