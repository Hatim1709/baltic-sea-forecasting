# Why the last forecast step does not need checkpointing

Short version: backward starts with the last step. If that step is not
checkpointed, its stored values are used immediately and freed, so the peak
memory is the same as with checkpointing and one forward pass is saved.

Use it today with `--ckpt_policy unroll --ckpt_unroll_steps <T-1>` (label
`unroll@k<T-1>` in the benchmark runner). The `unroll` policy itself is
unchanged on this branch. On `final/njord`, `--ckpt_policy auto` never checkpoints
the last step.

## The picture (T=3 steps; F = forward, B = backward, R = recompute)

Plain `unroll` (every step checkpointed):

```
forward :  F1 -> F2 -> F3                  stores only the small states
backward:  R3 -> B3 -> R2 -> B2 -> R1 -> B1
                 ^ the last step is run forward twice in a row: F3, then R3
```

With the last step left alone (`unroll@k2`):

```
forward :  F1 -> F2 -> F3*                 F3* keeps all its activations
backward:  B3  -> R2 -> B2 -> R1 -> B1     B3 uses them at once, no R3
```

## Why the memory peak does not change

Let `a` be the activations of one step (about 10.7 GiB at 1°, width 1024)
and `S` the fixed part (weights, optimizer, inputs).

- **Plain `unroll`.** The peak is `S + a`: it happens while one step is
  recomputed and differentiated (R then B). Only one step is in that state at
  any time; the other steps hold just their small state.
- **Last step left alone.** During F3* the earlier steps are checkpointed and
  hold almost nothing, so the memory is `S + a` (F3*'s own activations). Right
  after, B3 runs and frees them. Then the remaining steps go through R, B one
  at a time at `S + a`, as before.

Both peaks are `S + a`; the same stored activations are just used at a different
moment, so one forward pass (R3) is saved at no extra memory.

## Why not skip more steps

Every further step kept stored sits in memory at the same time as the others.
Each one adds one `a` (10.7 GiB) to the peak and saves one forward pass
(75 to 90 ms at T=6, not compiled). That is the straight line of partial unroll in `POLICIES.md`;
the last step is the only point on it with a saving but no memory price.

## What was measured

Time per update and peak memory. The A100 rows are from
`results/piora_2026-12-24_compiled/` (deterministic mode off), the last row is
from a quick check on the student cluster (deterministic mode, 2 launches).

| GPU, data, width | T | compiled | `unroll` | `unroll@k(T-1)` | time saved |
|---|---|---|---|---|---|
| A100, 1°, 1024 | 2 | no | 647 ms, 14.6 GiB | 570 ms, 14.6 GiB | 12% |
| A100, 1°, 1024 | 2 | yes | 484 ms, 13.2 GiB | 422 ms, 13.2 GiB | 13% |
| A100, 1°, 1024 | 6 | no | 1880 ms, 14.7 GiB | 1769 ms, 14.7 GiB | 6% |
| A100, 1°, 1024 | 6 | yes | 1341 ms, 13.2 GiB | 1296 ms, 13.3 GiB | 3% |
| A100, 0.25°, 256 | 2 | no | 1727 ms, 33.1 GiB | 1525 ms, 33.4 GiB | 12% |
| RTX 5060 Ti, 1°, 512 | 2 | no | 2591 ms, 7.5 GiB | 2006 ms, 7.5 GiB | 23% |

One forward pass is saved whatever T is, so the relative gain shrinks as T
grows. The older study in deterministic mode showed larger gains (22% at T=2, 7%
at T=6), because that mode makes recomputation more expensive. The loss matched
`off` exactly in the student-cluster launches: nothing is approximated, a step
that is not checkpointed is just the normal computation.

## Limits

- At T=1 the only step is the last one, so there is nothing to checkpoint:
  `unroll@k0` is `off`. For T=1 use `internal` or `latent+internal`.
- It gains nothing on top of `latent`. A last step stored in full needs more than
  `latent`'s smaller peak, so the stored step sets the peak again: compiled at
  T=6, `latent@k5` needs 13.3 GiB like `unroll@k5`, and `latent` 11.7 GiB.
- With `unroll+internal` the same argument should save one step's recompute.
  Not measured.
- On several GPUs the saved forward pass would also save one round of halo
  exchange. Not measured.
