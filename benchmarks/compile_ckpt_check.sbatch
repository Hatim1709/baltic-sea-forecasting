#!/bin/bash
# Quick check (about 1 h, one GPU) that --compile_layers works together with
# checkpointing. The A100 study failed here (CheckpointError, 750 vs 585
# tensors saved, torch 2.6, T=6, deterministic mode). This job asks which of
# the circumstances matter, on the student cluster:
#   A  T=2, deterministic (like the A100 study): every policy, eager and with
#      compile, including the nested ones that failed before (13 launches)
#   B  T=6 (the A100 failure was at T=6), no `off` (does not fit 16 GiB)
#   C  T=2 with --non_deterministic (the setting of the follow-up studies)
# Result of the first run (2026-12-18): only the nested policies fail, see
# benchmarks/results/student_cluster_2026-12-18_compile/. Both failures were
# fixed on 2026-12-24 (POLICIES.md). This check has not been repeated since.
# Each session's verdict (PASS/FAIL, REASON, FIX, and which policies work with
# --compile_layers) is printed as soon as that session ends; the job's exit
# code is 0 only if everything passed. QUICK=1 runs session A only.
# Submit (REPO, VENV, DATA exported in the login shell, see the instructions):
#   sbatch -A <course tag> --gpus=5060ti:1 --time=01:30:00 --export=ALL \
#     --output=$DATA/compile-check-%j.out $REPO/benchmarks/compile_ckpt_check.sbatch
. /etc/profile.d/modules.sh
module add cuda/12.9
source $VENV/bin/activate
export PYTHONPATH=$REPO WANDB_MODE=offline CC=/usr/bin/gcc CXX=/usr/bin/g++
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import sys, torch; print('python', sys.version.split()[0], 'torch', torch.__version__)"
git -C $REPO log --oneline -1
OUT=$DATA/compile_check
QUICK=${QUICK:-0}   # QUICK=1: only the first session, about 10 minutes
cd $DATA
RUN="python $REPO/benchmarks/run_ckpt_policy_benchmark.py --workdir $DATA --source $REPO --width 512 --launches 1 --measured 5 --skip_reference_check --keep_logs"
STATUS=0

# verdict SESSION_FOLDER: the answer for one session, printed at once
verdict() {
    echo
    echo "=================== VERDICT $1"
    # newest session folder only (older runs of this job stay on disk)
    python $REPO/benchmarks/compile_ckpt_verdict.py --json $OUT/$1/compile_support.json \
        $(ls -dt $OUT/$1/ckpt_policy_* | head -1) | tee $OUT/$1/verdict.txt
    [ "${PIPESTATUS[0]}" = 0 ] || STATUS=1
}

# train_model refuses the nested policies with compile; lift that to test them
export NJORD_ALLOW_COMPILE_NESTED=1
$RUN --output_dir $OUT/A_t2 --steps 2 --policies off off+compile unroll \
  unroll+compile internal internal+compile latent latent+compile \
  unroll+internal+compile unroll+selective+compile latent+internal+compile \
  latent+selective+compile selective+compile
verdict A_t2
if [ "$QUICK" != 1 ]; then
  $RUN --output_dir $OUT/B_t6 --steps 6 --policies unroll unroll+compile \
    internal+compile latent+compile
  verdict B_t6
  $RUN --output_dir $OUT/C_t2_nondet --steps 2 --non_deterministic \
    --policies off unroll unroll+compile internal+compile latent+compile
  verdict C_t2_nondet
fi

echo
echo "=================== ALL SESSIONS"
cat $OUT/*/verdict.txt > $OUT/verdict.txt
if [ $STATUS = 0 ]; then echo "COMPILE CHECK: PASS"; else echo "COMPILE CHECK: FAIL (reasons and fixes above, also in $OUT/verdict.txt)"; fi
exit $STATUS
