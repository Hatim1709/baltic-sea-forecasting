#!/bin/bash
#SBATCH --job-name=op-memory
#SBATCH --gpus=5060ti:1
#SBATCH --time=01:00:00
#SBATCH --output=op-memory-%j.out
#
# Memory after every operation for five checkpoint policies (off, unroll,
# internal, unroll+internal, latent), 5 launches each, then the plots.
# Separate from the Pareto study. See benchmarks/op_memory_run.py and
# benchmarks/op_memory_plot.py. 25 launches of about one minute each.
#
# On the ETH student cluster (16 GiB card), as for the compile check:
#   export REPO=$HOME/njord-dphpc/external/njord     # one variable per line
#   export DATA=/scratch/users/$USER/njord-data      # contains sample_data/
#   export VENV=$HOME/venv
#   sbatch -A <course tag> --export=ALL --output=$DATA/op-memory-%j.out \
#       $REPO/benchmarks/op_memory.sbatch
# Settings (environment): WIDTH=512 STEPS=2 LAUNCHES=5 POLICIES="off unroll ..."
# `off` must fit: width 512 allows T=2 on 16 GiB; on an A100 use WIDTH=1024
# STEPS=3. DRY_RUN=1 prints the commands only.
set -eu
REPO=${REPO:-$HOME/baltic-sea-forecasting}
DATA=${DATA:-$HOME/njord-data}
VENV=${VENV:-$HOME/venvs/njord}
WIDTH=${WIDTH:-512}
STEPS=${STEPS:-2}
LAUNCHES=${LAUNCHES:-5}
POLICIES=${POLICIES:-"off unroll internal unroll+internal latent"}
OUT=${OUT:-$DATA/op_memory}

. /etc/profile.d/modules.sh 2>/dev/null || true
module add cuda/12.9 2>/dev/null || true
source "$VENV/bin/activate"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=offline
export CC=${CC:-/usr/bin/gcc} CXX=${CXX:-/usr/bin/g++}
[ -d "$DATA/sample_data" ] || { echo "no sample_data/ in $DATA" >&2; exit 1; }
echo "commit $(git -C "$REPO" rev-parse --short HEAD), branch $(git -C "$REPO" branch --show-current)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -c "import torch; print('torch', torch.__version__)"
dry=""
[ "${DRY_RUN:-0}" = 1 ] && dry="--dry_run"
# shellcheck disable=SC2086
python "$REPO/benchmarks/op_memory_run.py" --workdir "$DATA" --output_dir "$OUT" \
    --width "$WIDTH" --steps "$STEPS" --launches "$LAUNCHES" \
    --policies $POLICIES $dry || echo "some launches failed (see above)"
[ -n "$dry" ] && exit 0
python "$REPO/benchmarks/op_memory_plot.py" "$OUT" --out_dir "$OUT/plots"
echo
echo "Plots and table: $OUT/plots (op_memory_panels.png, op_memory_overlay.png, op_memory_table.csv)"
