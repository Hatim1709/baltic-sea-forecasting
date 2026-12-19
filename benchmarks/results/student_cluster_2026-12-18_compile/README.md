# Student cluster, 18 December 2026: does `--compile_layers` work with checkpointing?

Run by Nils with `compile_ckpt_check.sbatch` (first version, commit `6c59a78`);
raw output: `verdict.txt` here, launch folders under
`/scratch/users/nkienle/njord-data/compile_check/` on the cluster. torch 2.8.0
(the A100 failure was on torch 2.6.0), RTX 5060 Ti, width 512, 1 launch per
variant, so a pass/fail check, not report data.

## Results (two runs; second run in `verdict_run2.txt`)

1. **Compile works with the single-level policies**: `off`, `unroll`,
   `internal` and `latent` with `--compile_layers` completed and passed the
   audit at T=2 (deterministic and not) and, for `unroll`, `internal` and
   `latent`, at T=6.
2. **It fails for two kinds of policy**, in every session:
   - nested policies (`unroll+internal`, `latent+internal`): `CheckpointError`,
     as on the A100 with torch 2.6; determinism, T and torch version do not
     change it;
   - every selective policy (`selective`, `unroll+selective`,
     `latent+selective`): the compiler backend fails. The reason is not read
     yet (the first run's verdict text blamed gcc/triton, which was wrong: the
     other compiled launches of the same job passed). `train_model` refuses
     both kinds at start-up (`checkpointing.compile_conflict`).
3. **Memory with compile** (T=2, deterministic): `off` 13,115 to 10,802 MiB,
   `unroll` 7,675 to 6,012, `internal` 7,080 to 5,394, `latent` 6,815 to
   5,244, i.e. 18 to 24% less. `latent+compile` (5,244 MiB) is as small as
   eager `unroll+internal` (5,335 MiB).
4. **Time: compile looks 4.5x faster only in deterministic mode.** `unroll`:
   2,592 ms eager against 574 ms compiled (deterministic) but 809 against 509
   ms without determinism (0.63x). Eager `off` costs 1,460 ms deterministic
   against 533 ms not, so determinism makes eager 2.7x slower, while compiled
   runs are 574 ms or 509 ms either way: compiled code does not pay for it
   (probably it does not honour it; not checked). Compare eager and compiled
   only in the same mode; the like-for-like gain is 0.63x for `unroll` in
   non-deterministic mode (eager `internal` and `latent` were not run there).
   Piora (torch 2.6) showed only 0.93x for `off+compile` in deterministic
   mode, so the torch version matters too.
5. The first run's T=6 failures of `unroll` and `unroll+compile` were a test
   bug (6 samples at T=6, one 10-batch epoch); fixed, and they pass now.

Losses of the compiled launches were within the verdict limit (1e-2) of `off`;
exact values are in `launches.csv` on the cluster.
