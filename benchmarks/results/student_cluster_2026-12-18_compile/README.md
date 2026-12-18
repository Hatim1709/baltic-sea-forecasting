# Student cluster, 18 December 2026: does `--compile_layers` work with checkpointing?

Run by Nils with `compile_ckpt_check.sbatch` (first version, commit `6c59a78`);
raw output: `verdict.txt` here, launch folders under
`/scratch/users/nkienle/njord-data/compile_check/` on the cluster. torch 2.8.0
(the A100 failure was on torch 2.6.0), RTX 5060 Ti, width 512, 1 launch per
variant, so a pass/fail check, not report data.

## Results

1. **Each level alone works with compile**: `unroll+compile`, `internal+compile`
   and `latent+compile` completed and passed the audit (T=2, deterministic;
   `unroll+compile` also without determinism). So compile + checkpointing is
   not broken in general; the A100 failure was specific to what was run there.
2. **The nested policy fails**: `unroll+internal+compile` stopped with
   `torch.utils.checkpoint.CheckpointError` in all three sessions (T=2 and T=6,
   deterministic and not), as on the A100 (torch 2.6). Determinism and torch
   version are therefore not the cause. The other nested policies
   (`unroll+selective`, `latent+internal`, `latent+selective`) were not in
   this run; they are in the second version of the check and are refused at
   start-up by `train_model` until measured (`checkpointing.compile_conflict`).
3. **The T=6 launches of `unroll` and `unroll+compile` are a bug in the
   test, not a compile result**: they ran 6 updates instead of 10. The sample
   data has only 6 training samples at T=6 and the runner asked for one epoch
   of 10 batches. Fixed: the runner now uses epochs of 5 batches (the old
   25-update runs, 5 x 5, are unchanged). T=6 needs a rerun.
4. **Unexplained, do not quote yet:** `off+compile` is 0.30x the time of `off`
   in deterministic mode (434 vs 1458 ms), but on the A100 it was 0.93x. Eager
   `off` is 0.36x in non-deterministic mode (526 ms), so deterministic mode
   costs about 2.8x here, and compiled code may not honour it (the compiled
   runs then are not like for like). The second version of the check runs
   every policy eagerly and compiled in the same session to give ratios.

Not measured here: losses of the compiled launches were within the verdict
limit (1e-2) of `off`; the exact values are in `launches.csv` on the cluster.
