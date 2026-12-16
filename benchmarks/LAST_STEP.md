# Why the last forecast step does not need checkpointing

Short version: backward starts with the last step. If that step is not
checkpointed, its stored values are used immediately and freed, so the peak
memory is the same as with checkpointing and one forward pass is saved.

Use it today with `--ckpt_policy unroll --ckpt_unroll_steps <T-1>` (label
`unroll@k<T-1>` in the benchmark runner). The `unroll` policy itself is
unchanged; making this the default is still a decision to take.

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
(about 570 ms). That is the straight line of partial unroll in `POLICIES.md`;
the last step is the only point on it with a saving but no memory price.

## What was measured

| GPU, width | T | `unroll` | `unroll@k(T-1)` | saved |
|---|---|---|---|---|
| A100, 1024 | 2 | 2,584 ms, 18,734 MiB | 2,008 ms, 18,747 MiB | 576 ms (22%) |
| A100, 1024 | 6 | 7,708 ms, 18,814 MiB | 7,143 ms, 18,826 MiB | 565 ms (7.3%) |
| RTX 5060 Ti, 512 | 2 | 2,591 ms, 7,675 MiB | 2,006 ms, 7,685 MiB | 585 ms (22.6%) |

(Pareto study, 8 launches; student cluster, 2 launches.) The saving is about
one step's forward pass (about 570 ms) each time, independent of T, as the
argument predicts; so the relative gain shrinks as T grows (22% at T=2, 7% at
T=6). Memory differs by 10 to 13 MiB. The loss matched `off` exactly in the
student-cluster launches (difference 0.0): nothing is approximated, a step
that is not checkpointed is just the normal computation.

Strictly, plain `unroll` uses 12 MiB less at T=6, so the collector still
lists it as non-dominated; for any practical purpose the two use the same
memory.

## Limits

- At T=1 the only step is the last one, so there is nothing to checkpoint:
  `unroll@k0` is `off`. For T=1 use `internal`, `selective` or the nested
  policies.
- It does not combine with `latent`: a last step stored in full needs more
  than `latent`'s smaller peak, so the stored step would set the peak again.
  A last step with only its first block (the encoder) checkpointed might
  work; not built.
- Measured for plain `unroll` only. With `unroll+internal` the same argument
  should save one step's recompute, but this was not measured.
- On several GPUs the saved forward pass would also save one round of halo
  exchange; not measured.
