#!/bin/bash
#SBATCH --job-name=njord-leakfix
#SBATCH --partition=defq
#SBATCH --nodelist=piora2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=01:15:00
#SBATCH --output=/home/hatim1709/njord-pareto-compiled-20261224/slurm-%x-%j.out
# Fix of the memory growth of compiled nested checkpoints, on one A100:
# 1. peak memory over 25 updates (1 degree T=6 width 1024; 0.25 degree T=1)
# 2. does the fix change the time of the simple compiled policies? runtime
#    (without the fix, used by the study) and runtime-fix in alternating blocks
set -uo pipefail
ROOT="$HOME/njord-pareto-compiled-20261224"
OUT="/scratch/$USER/njord/pareto-compiled-20261224-leak/job-$SLURM_JOB_ID"; mkdir -p "$OUT"; cd "$OUT"
ln -sfn "/scratch/$USER/njord/sample_data" sample_data
export CC=/usr/bin/gcc CXX=/usr/bin/g++ WANDB_MODE=offline TORCHINDUCTOR_CACHE_DIR="$OUT/inductor-cache"
source "$HOME/.venvs/njord-learning/bin/activate"
nvidia-smi --query-gpu=name --format=csv,noheader | head -1
bench() {  # runtime session width steps launches flags variants
  local rt=$1 name=$2 width=$3 steps=$4 n=$5 flags=$6; shift 6
  # shellcheck disable=SC2086
  PYTHONPATH="$ROOT/$rt" python "$ROOT/$rt/benchmarks/run_ckpt_policy_benchmark.py" --workdir "$OUT" --session_dir "$OUT/$name" \
    --width "$width" --steps "$steps" --launches "$n" --measured 20 --seed 1 --timeout 1200 --non_deterministic $flags --policies "$@" > "$name.log" 2>&1
  echo "$name: exit $?"
  for f in "$name"/*_r*/step-meas*.csv; do
    echo "  $(basename "$(dirname "$f")"): $(awk -F, 'NR==3{a=$5} NR>2{if($5>m)m=$5; l=$5; if(NR>6){s+=$4;k++}} END{printf "peak update 2 %.0f, last %.0f, highest %.0f MiB, updates %d, mean %.1f ms", a,l,m,NR-1,s/k}' "$f")"
  done
}
bench runtime-fix nested-t6 1024 6 1 "" latent+internal+compile unroll+internal+compile latent+internal unroll+internal
bench runtime-fix nested-q1 256 1 1 "--scale 0p25 --data_dir /scratch/$USER/njord/data_0p25" latent+internal+compile latent+internal
for block in 1 2 3; do
  bench runtime "old-$block" 1024 2 1 "" internal+compile latent+compile
  bench runtime-fix "new-$block" 1024 2 1 "" internal+compile latent+compile
done
