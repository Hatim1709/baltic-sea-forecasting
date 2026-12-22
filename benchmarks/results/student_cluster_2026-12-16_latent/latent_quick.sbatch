#!/bin/bash
# The job script used (submitted with
#   sbatch -A <course tag> --gpus=5060ti:1 --time=01:00:00 --export=ALL \
#     --output=$DATA/latent-quick-%j.out $DATA/latent_quick.sbatch
# with REPO, VENV and DATA exported in the login shell).
. /etc/profile.d/modules.sh
module add cuda/12.9
source $VENV/bin/activate
export PYTHONPATH=$REPO WANDB_MODE=offline CC=/usr/bin/gcc CXX=/usr/bin/g++
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
git -C $REPO log --oneline -1
cd $DATA
python $REPO/benchmarks/run_ckpt_policy_benchmark.py --workdir $DATA --source $REPO \
  --output_dir $DATA/latent_quick --width 512 --steps 2 --launches 2 --measured 5 \
  --policies off unroll unroll@k1 unroll+internal latent latent+internal \
  --skip_reference_check
