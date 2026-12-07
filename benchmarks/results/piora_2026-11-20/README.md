# Piora A100 run, 2026-11-20 (Hatim)

Job 87918 on piora2, branch `nils`, commit `e78376e`, torch 2.6.0+cu124,
reference workload (GraphEFM, hierarchical graph, d=1024, bf16, CRPS 0,
latent 16). `run_info.txt`, `preflight.txt`, `probe.txt` (compile probe, run
before the `num_rec` fix: 84 graph breaks), `summary_t{2,4,6}.md/csv` (policy
tables) and `launches_t{2,4,6}.csv` (one row per launch, all 60 passed the
audit). Interpreted in `../../RESULTS.md`.
