# Checkpointing results (reference workload, 1 x A100 80 GB)

Workload: GraphEFM, hierarchical graph, d=1024, bf16, CRPS 0, latent 16
(Hatim's shared reference, 1° grid). Job 87918 on piora2, branch `nils`,
commit `e78376e`, torch 2.6.0+cu124. Memory in MiB, time relative to `off`.

**Status 2026-12-16.** This page records the first A100 study (3 launches at
T=4 and T=6). The current picture, with 8 launches per point, partial unroll
and the latent split, is in `POLICIES.md`; where numbers differ, those win.

## What the policies mean

| Policy | What is thrown away and recomputed in backward |
|---|---|
| `off` | nothing (all activations kept) |
| `unroll` | everything inside one forecast step (only the state between steps is kept) |
| `internal` | everything inside each GNN layer |
| `selective` | per layer, but matrix-multiplication results are kept (PyTorch SAC) |
| `unroll+internal` | both (nested); measured at T=2 only, see below |
| `unroll+selective` | both (nested) |

## Remark: the last forecast step does not need checkpointing

Found in the Pareto study (2026-12-15): leaving the last step uncheckpointed
(`--ckpt_unroll_steps T-1`) saves one forward pass at the same peak memory
(T=2: 2008 instead of 2584 ms; T=6: 7143 instead of 7708 ms; about 18.4 GiB
both). Explanation, measurements and limits in `LAST_STEP.md`. The `unroll`
policy itself is unchanged.

## Peak memory

| Policy | T=2 | T=4 | T=6 | growth per extra step |
|---|---|---|---|---|
| off | 29692 | 51619 | 73540 | ~10.7 GiB |
| selective | 21859 | 34567 | 47270 | ~6.2 GiB |
| internal | 17218 | 24626 | 32028 | ~3.6 GiB |
| unroll | 18734 | 18780 | 18814 | ~20 MiB |
| unroll+selective | 19074 | 24418 | 29763 | ~2.7 GiB |

Time: `internal` 1.79x, `selective` 1.76x, `unroll` 1.81x,
`unroll+selective` about 2.57x of `off` (off: 1424 / 2827 / 4242 ms).

## Findings

1. Every single-level policy costs about 1.8x time. For T of 4 and more,
   `unroll` has the lowest memory of them (flat in T). At T=2 `internal` is
   slightly lower (17.2 vs 18.7 GiB) and about equally fast, so `unroll` is
   not on the frontier there. `selective` saves little over `internal`. Only
   nesting `unroll+internal` goes lower: 13.7 GiB at T=2 for 2.39x time
   (Hatim's run of 2026-11-19 at an earlier commit, 29.0 GiB for `off`). The
   Pareto study later measured it at T=1, 2, 6: 13,525 / 13,988 / 14,080 MiB
   at 2.55 / 2.54 / 2.58x, i.e. the memory floor at every T.
2. Memory is linear in T: peak = S + T*a (a about 10.7 GiB per step). The
   fitted S of about 7.8 GiB is not only weights and optimizer: the profile
   at width 512 shows weights and optimizer are small, and about 30% of a
   one-step peak is short-lived temporary buffers. `unroll` pays S + one
   step, because only the small state between steps is stored (hence ~20 MiB
   per extra step).
3. Nesting selective checkpoints (`unroll+selective`) is dominated: 2.57x time
   and no better peak than `unroll`. Its memory grows with T (2.7 GiB per step) because the matmul
   outputs kept by the inner selective checkpoints live in the checkpoint's
   own cache, which the outer step checkpoint does not release before
   backward (CPU test `test_nested_selective_keeps_matmul_outputs_of_every_step`).
4. Extrapolated fit on 80 GB: `off` up to T=6, `selective` about T=11,
   `internal` about T=19, `unroll` unbounded (floor: one step must fit).
5. Cheap gain available: checkpoint only as many steps as the budget needs
   (`--ckpt_unroll_steps K`, `plan_unroll_steps.py`). Predicted for T=6, K=3:
   about 40,654 MiB at about 1.4x time. Measured in the Pareto study: 40,714
   MiB at 1.40x (K=1..5 in `POLICIES.md`). The profile suggests this is the
   best a finer policy can do (REPORT_2026-11-26.md).
6. Raw outputs: `results/piora_2026-11-20/`. This run used 3 launches per
   policy at T=4 and T=6 (6 at T=2): enough to see the trend, thin for
   intervals. The Pareto study (PARETO.md, done 2026-12-15) repeated it with 8
   launches and added `unroll+internal` at every T.

## torch.compile

It ran only with `CC=/usr/bin/gcc CXX=/usr/bin/g++` (now set in the sbatch).
The 84 graph breaks came from one line: `num_rec = edge_index[1].max() + 1`
is a tensor, but PyG's scatter needs a plain size. Fixed with `int(...)`
(`d1a7b05`); zero graph breaks afterwards, same gradients. Compiling the GNN
layers (`--compile_layers`) was then measured on the student cluster at width
512: about 8-9% less time and 8-12% less memory (REPORT_2026-11-26.md).
Whole-model compile with a memory budget is still untested.

## Caveats

- Benchmark is 1° with d=1024; the paper's production run is 0.25°, so the
  1.8x may not transfer. The paper trains mostly with T=1; T=7 only in the
  final fine-tuning (about 1,970 GPUh of about 8,930).
- Recompute costs about 0.78 of a forward+backward step. The profile at
  width 512 shows why in part: the forward pass is about 3.5x slower than backward
  and scales linearly with width (bandwidth-bound), but what inside the
  forward pass dominates is still unknown (needs a GPU operation profile).
- All runs use `deterministic=True` (hard-coded in `train_model.py`), which
  slows updates about 4x and may shift the ratios; re-check with it off.
- Single GPU only. On a partitioned graph recomputation can repeat
  communication unless halo data is stored (see PLANNER.md).
