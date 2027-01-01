# Piora A100 run, 2026-11-20 (Hatim)

Job 87918 on piora2, branch `nils`, commit `e78376e`, torch 2.6.0+cu124,
reference workload (GraphEFM, hierarchical graph, d=1024, bf16, CRPS 0,
latent 16). `run_info.txt`, `preflight.txt`, `summary_t{2,4,6}.md/csv` (policy
tables) and `launches_t{2,4,6}.csv` (one row per launch, all 60 passed the
audit). Superseded by `../piora_2026-12-24_compiled/` (this run used deterministic mode); the job script and the compile probe of that run were removed as superseded (`piora_pareto.sbatch` replaces them).
