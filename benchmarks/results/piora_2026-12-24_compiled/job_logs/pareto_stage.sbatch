#!/bin/bash
#SBATCH --job-name=njord-pareto
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --output=/home/hatim1709/njord-pareto-compiled-20261224/slurm-%x-%j.out
# One stage of the repeated Pareto study (benchmarks/PARETO.md, "Repeat with
# working compiled checkpointing") on one A100: STUDY and STAGE are set at
# submission; STAGE=smoke runs a short check of the compiled variants instead.
set -uo pipefail
ROOT="$HOME/njord-pareto-compiled-20261224"
BASE="/scratch/$USER/njord/pareto-compiled-20261224"
export REPO="$ROOT/${RUNTIME:-runtime}"
export CC=/usr/bin/gcc CXX=/usr/bin/g++
export WORKDIR="$BASE/work-$STAGE" OUT="$BASE/results/${STUDY:-smoke}/$STAGE"
export TORCHINDUCTOR_CACHE_DIR="$WORKDIR/inductor-cache"
mkdir -p "$WORKDIR" "$OUT"
ln -sfn "/scratch/$USER/njord/sample_data" "$WORKDIR/sample_data"
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "job $SLURM_JOB_ID on $(hostname), $gpu, stage $STAGE, $(git -C "$REPO" rev-parse HEAD)"
case "$gpu" in *A100*) ;; *) echo "not an A100"; exit 1 ;; esac
if [ "$STAGE" != smoke ]; then
    # outer stage folder holds design, environment and the session folder
    STAGES="env preflight $STAGE" bash "$REPO/benchmarks/piora_pareto.sbatch"
    exit $?
fi
source "$HOME/.venvs/njord-learning/bin/activate"
export PYTHONPATH="$REPO" WANDB_MODE=offline
cd "$WORKDIR"
status=0
smoke() {  # name, width, steps, flags, variants
    local name=$1 width=$2 steps=$3 flags=$4; shift 4
    # shellcheck disable=SC2086
    python "$REPO/benchmarks/run_ckpt_policy_benchmark.py" --workdir "$WORKDIR" \
        --session_dir "$OUT/$name" --width "$width" --steps "$steps" --launches 1 \
        --measured 5 --seed 1 --timeout 1200 --non_deterministic $flags \
        --policies "$@" || status=1
}
smoke t2 1024 2 "" off off+compile unroll+compile unroll@k1+compile internal+compile \
    latent+compile latent@k1+compile unroll+internal+compile latent+internal+compile
smoke t6 1024 6 "" off off+compile latent+internal+compile
smoke q1 256 1 "--scale 0p25 --data_dir /scratch/$USER/njord/data_0p25" off latent+internal+compile
echo; cat "$OUT"/*/summary.md
bad=$(python - "$OUT" <<'PY'
import csv, glob, sys
rows = [r for f in glob.glob(sys.argv[1] + "/*/launches.csv") for r in csv.DictReader(open(f))]
print(sum(r["status"] != "completed" for r in rows) + (14 - len(rows)))
PY
)
find "$WORKDIR" -name '*.ckpt' | head -3
echo "smoke: $bad launches missing or not completed"
[ "$bad" = 0 ] && [ "$status" = 0 ]
