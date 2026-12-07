# Student-cluster profiling data, 2026-11-26

ETH D-INFK student cluster, one RTX 5060 Ti (16 GiB), torch 2.8.0 (cu128),
branch `nils` (profiler added in `e7921b0`, `7535328` for the dtype split),
1 degree sample data (deinal/njord-sample-data), GraphEFM hierarchical graph.
Width 512 unless stated. Texts are the outputs as pasted from the terminal.

- report_width512.txt: full report (phases, saved memory per region, "keep"
  prediction, what was alive at the peak) of `profile_peak.py`
- hookfree_update_times_width512.txt: update times without the profiler
- width256_phases.txt: the same phases at half the width
- saved_by_dtype_width512.txt: saved memory per number format
- A PyTorch operation table (`--profile_kernels`) was also made, but no GPU
  events were recorded on this cluster, so it only showed CPU time (57% in
  dtype copies) and was not kept; repeat it on Piora.

The raw `profile_step.json` and `memory_snapshot.pickle` files were not copied
off the cluster (/scratch/users/nkienle/njord-data/profile_runs_*/).
