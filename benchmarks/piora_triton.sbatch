#!/bin/bash
#SBATCH --job-name=triton-attention
#SBATCH --partition=defq
#SBATCH --nodelist=piora2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#
# Fused Triton attention kernels and the exact speed-up options on a GPU:
#   preflight - versions, GPU, data, Triton compiles a kernel
#   tests     - kernel and backend tests on the GPU (correctness first)
#   layer     - per-site layer benchmark (time, activation memory, CUDA
#               peak, difference to the original layer) at d=256 and d=1024
#   model     - real GraphEFM, CRPS training step and ensemble forecast,
#               every option against the baseline (d=256, sample data)
#
# Start it from the checkout root (the folder that contains benchmarks/), on
# the branch with neural_lam/triton_attention.py:
#   module load slurm/slurm/23.02.7
#   mkdir -p /scratch/$USER/njord/triton_attention
#   sbatch --output=/scratch/$USER/njord/triton_attention/slurm-%j.out \
#       benchmarks/piora_triton.sbatch
#
# Optional environment variables (sbatch --export=ALL,STAGES=tests ...):
#   STAGES   stages to run (default "preflight tests layer model")
#   VENV     virtual environment (default $HOME/.venvs/njord-learning)
#   DATA     sample data folder (default /scratch/$USER/njord/sample_data)
#   OUT      results folder (default /scratch/$USER/njord/triton_attention)
#   FORCE=1  repeat stages that already finished
# A stage that finished is skipped when the job is submitted again, so a job
# that hit the time limit can simply be resubmitted.

set -u

STAGES=${STAGES:-"preflight tests layer model"}
VENV=${VENV:-$HOME/.venvs/njord-learning}
DATA=${DATA:-/scratch/$USER/njord/sample_data}
OUT=${OUT:-/scratch/$USER/njord/triton_attention}
FORCE=${FORCE:-0}

die() { echo "ERROR: $*" >&2; exit 1; }

# --- the checkout (under sbatch this file is a copy in Slurm's spool)
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." 2>/dev/null && pwd)"
if [ -n "${REPO:-}" ]; then :
elif [ -f "$here/neural_lam/triton_attention.py" ]; then REPO=$here
elif [ -f "${SLURM_SUBMIT_DIR:-.}/neural_lam/triton_attention.py" ]; then
    REPO=${SLURM_SUBMIT_DIR:-.}
else die "run from the checkout root (with neural_lam/triton_attention.py)"; fi
REPO="$(cd "$REPO" && pwd)"

[ -f "$VENV/bin/activate" ] || die "virtual environment not found: $VENV"
source "$VENV/bin/activate"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=disabled
# torch.compile / Triton need a C compiler; on Piora the gcc module points
# to a path that does not exist, so use the system compiler
export CC=${CC:-/usr/bin/gcc}
export CXX=${CXX:-/usr/bin/g++}
unset TRITON_INTERPRET
[ -f "$DATA/global_ocean_1.yaml" ] || die "sample data not found: $DATA"
mkdir -p "$OUT" || die "cannot create $OUT"

{
    echo "started  : $(date -u +%Y-%m-%dT%H:%M:%SZ) on $(hostname)"
    echo "job      : ${SLURM_JOB_ID:-interactive}"
    echo "checkout : $REPO"
    echo "branch   : $(git -C "$REPO" branch --show-current)"
    echo "commit   : $(git -C "$REPO" rev-parse HEAD)"
    echo "dirty    : $(git -C "$REPO" status --short | wc -l) changed files"
    echo "stages   : $STAGES"
} | tee "$OUT/run_info.txt"

FAILED=""
# run_stage NAME FUNCTION: skip finished stages, remember failures
run_stage() {
    local name=$1; shift
    if [ -f "$OUT/$name.done" ] && [ "$FORCE" != 1 ]; then
        echo ">>> $name already done, skipping"; return
    fi
    echo ">>> $name started $(date -u +%H:%M:%S)"
    if "$@"; then
        touch "$OUT/$name.done"; echo ">>> $name finished"
    else
        FAILED="$FAILED $name"; echo ">>> $name FAILED"
    fi
}

stage_preflight() {
    nvidia-smi > "$OUT/nvidia-smi.txt" 2>&1
    python - <<'EOF' 2>&1 | tee "$OUT/preflight.txt"
import sys, torch, triton
from neural_lam import triton_attention
print("python", sys.version.split()[0])
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("triton", triton.__version__)
print("gpu", torch.cuda.get_device_name(0))
assert triton_attention.available("cuda"), "triton kernels not available"
# compile and run the kernel once on a tiny graph
q = torch.randn(1, 3, 1, 4, device="cuda", requires_grad=True)
k = torch.randn(1, 4, 1, 4, device="cuda", requires_grad=True)
v = torch.randn(1, 4, 1, 4, device="cuda", requires_grad=True)
rowptr = torch.tensor([0, 2, 4, 5], device="cuda")
col = torch.tensor([0, 1, 2, 3, 0], device="cuda")
eid = torch.arange(5, device="cuda")
out, _ = triton_attention.fused_edge_attention(
    q, k, v, None, None, None, None, rowptr, col, eid, 0.5, 2)
out.sum().backward()
print("kernel forward + backward ok")
print("PREFLIGHT: all fine")
EOF
    grep -q "PREFLIGHT: all fine" "$OUT/preflight.txt"
}

stage_tests() {
    (cd "$REPO" && python -m pytest -q -p no:cacheprovider --noconftest \
        tests/test_triton_attention.py tests/test_bipartite_attention.py \
        tests/test_attention_sites.py tests/test_graph_embedding_cache.py \
        tests/test_sparse_attention.py) 2>&1 | tee "$OUT/tests.txt"
    return "${PIPESTATUS[0]}"
}

stage_layer() {
    local status=0
    for width in 256 1024; do
        (cd "$REPO" && python benchmarks/bipartite_attention_speed.py \
            --device cuda --bf16 --assoc --fold --compile --d "$width") 2>&1 \
            | tee "$OUT/layer_d$width.txt"
        [ "${PIPESTATUS[0]}" = 0 ] || status=1
    done
    return $status
}

stage_model() {
    (cd "$REPO" && python benchmarks/graph_efm_options.py \
        --device cuda --bf16 --repeats 5 --members 5 \
        --config_path "$DATA/global_ocean_1.yaml" \
        --graph global_cluster_graph \
        --hidden_dim 256 --hidden_dim_grid 128 --hidden_dim_mesh_nodes 128 \
        --hidden_dim_edge 64 --attention_sites all --attention_heads 1 \
        --ar_steps_eval 2) 2>&1 | tee "$OUT/model_d256.txt"
    return "${PIPESTATUS[0]}"
}

for stage in $STAGES; do
    case $stage in
        preflight) run_stage preflight stage_preflight ;;
        tests)     run_stage tests stage_tests ;;
        layer)     run_stage layer stage_layer ;;
        model)     run_stage model stage_model ;;
        *) echo "unknown stage: $stage"; FAILED="$FAILED $stage" ;;
    esac
    # Stop after a failed correctness stage: timings of wrong kernels are
    # meaningless
    case " $FAILED " in *" preflight "*|*" tests "*) break ;; esac
done

echo "finished : $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$OUT/run_info.txt"
if [ -n "$FAILED" ]; then echo "FAILED stages:$FAILED"; exit 1; fi
echo "ALL STAGES PASSED"
