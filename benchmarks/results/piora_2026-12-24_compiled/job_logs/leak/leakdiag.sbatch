#!/bin/bash
#SBATCH --job-name=njord-leak
#SBATCH --partition=defq
#SBATCH --nodelist=piora[1-2]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --output=/home/hatim1709/njord-pareto-compiled-20261224/slurm-%x-%j.out
# Memory growth of compiled nested checkpoints on one GPU: one change per case
set -uo pipefail
ROOT="$HOME/njord-pareto-compiled-20261224"; REPO="$ROOT/runtime"
OUT="/scratch/$USER/njord/pareto-compiled-20261224-leak/job-$SLURM_JOB_ID"; mkdir -p "$OUT"; cd "$OUT"
export CC=/usr/bin/gcc CXX=/usr/bin/g++ PYTHONPATH="$REPO" WANDB_MODE=offline OMP_NUM_THREADS=2
for name in $(env | grep -o '^SLURM_[A-Za-z0-9_]*'); do unset "$name"; done
source "$HOME/.venvs/njord-learning/bin/activate"
nvidia-smi --query-gpu=name --format=csv,noheader
run() {  # name case policy precision compile
  mkdir -p "$1"; ( cd "$1"; ln -sfn "/scratch/$USER/njord/sample_data" sample_data
  MASTER_PORT=$((20000 + RANDOM % 20000)) timeout -k 5 300 python "$ROOT/leakdiag.py" "$2" --config_path sample_data/global_ocean_1.yaml --model graph_efm --graph global_hierarchical_graph \
   --latent_dim 16 --processor_layers 3 --encoder_processor_layers 1 --prior_processor_layers 1 --hidden_layers 1 --input_steps 2 --batch_size 1 --num_workers 1 \
   --precision "$4" --num_nodes 1 --seed 42 --lr 0.001 --min_lr 0.001 --kl_beta 0.1 --crps_weight 0 --ar_steps_eval 2 --val_steps_to_log 1 2 --limit_val_batches 0 \
   --num_sanity_val_steps 0 --hidden_dim 256 --hidden_dim_grid 128 --hidden_dim_mesh_nodes 128 --hidden_dim_edge 64 --ar_steps_train 2 --epochs 1 --limit_train_batches 8 \
   --no_checkpoints --non_deterministic --ckpt_policy "$3" $5 > train.log 2>&1
  echo "$1: $(tail -n +2 step-meas*.csv | cut -d, -f5 | cut -d. -f1 | tr '\n' ' ') $(grep -aoE '^[A-Za-z_.]*(Error|Exception)[^│]{0,150}' train.log | tail -1)" ); }
C=--compile_layers; P=latent+internal; B=bf16-mixed
run eager none $P $B "" & run base none $P $B $C & run gc gc $P $B $C & run noddp noddp $P $B $C & wait
run fp32 none $P 32-true $C & run aot aot $P $B $C & run nostop nostop $P $B $C & run unroll-internal none unroll+internal $B $C & wait
run noddp-gc noddp+gc $P $B $C & run aot-gc aot+gc $P $B $C & run internal none internal $B $C & run latent none latent $B $C & wait
