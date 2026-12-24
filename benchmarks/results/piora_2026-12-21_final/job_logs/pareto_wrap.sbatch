#!/bin/bash
#SBATCH --job-name=ckpt-pareto
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=06:00:00
# Wrapper (Hatim): runs Nils' piora_pareto.sbatch unchanged, and deletes each
# launch's last.ckpt (about 1.5 GB, written by train_model's ModelCheckpoint)
# once it has not changed for 2 minutes, so /scratch does not fill up.
set -u
mkdir -p "$WORKDIR/saved_models"
( while true; do find "$WORKDIR/saved_models" -name last.ckpt -mmin +2 -delete 2>/dev/null; find "$WORKDIR/saved_models" -mindepth 1 -maxdepth 1 -type d -empty -mmin +2 -delete 2>/dev/null; sleep 60; done ) &
CLEAN=$!
bash "$REPO/benchmarks/piora_pareto.sbatch"
rc=$?
kill $CLEAN 2>/dev/null
find "$WORKDIR/saved_models" -name last.ckpt -delete 2>/dev/null
find "$WORKDIR/saved_models" -mindepth 1 -maxdepth 1 -type d -empty -delete 2>/dev/null
df -h /scratch | tail -1
exit $rc
