#!/bin/bash
#SBATCH --job-name=ckpt-pareto
#SBATCH --partition=defq
#SBATCH --nodelist=piora2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/hatim1709/njord/slurm-ckpt-pareto-%j.out
#
# Memory/time Pareto study of the checkpoint policies on the shared reference
# workload (GraphEFM, hierarchical graph, d=1024, bf16, CRPS 0, latent 16).
# Design and reasons: benchmarks/PARETO.md, benchmarks/pareto_design.py.
#
# Stages (in this order; every one is optional and resumable):
#   selftest   forward_work.py and roofline_probe.py on a tiny model (seconds)
#   env        hardware / software / clock record (always written, cheap)
#   preflight  code, GPU, data, reference workload, torch.compile
#   roofline   roofline_probe.py, 5 fresh processes -> measured peak
#              bandwidth and compute of THIS GPU
#   work       forward_work.py: FLOPs and bytes of one update (width 1024,
#              1 forecast step, policy off) + phase times
#   profile    profile_peak.py: per-region memory/time (is the cost per GiB
#              of stored activations the same everywhere?) + kernel table
#   t6_main    T=6: 6 policies + partial unroll k=1..5   (about 5.5 h)
#   t2_main    T=2: 6 policies + partial unroll k=1      (about 1.6 h)
#   t1_main    T=1: 6 policies                           (about 0.8 h)
#   t6_compile T=6: off/unroll/unroll+internal, eager and --compile_layers
#                                                        (about 3.5 h)
#   collect    pareto_collect.py: tables with 95% intervals (seconds)
# Total about 12 GPU hours at 8 launches per variant. The job limit is 6 h;
# RESUBMIT THE SAME COMMAND until it prints "ALL STAGES DONE". Finished
# launches are never repeated (each benchmark stage keeps one session folder
# and resumes it), and an interrupted launch is set aside, not overwritten.
#
# Start from the checkout root (the folder that contains benchmarks/):
#   cd ~/njord-dphpc/external/njord && git fetch origin && git switch nils && git pull --ff-only
#   DRY_RUN=1 bash benchmarks/piora_pareto.sbatch     # plan only, no GPU
#   module load slurm/slurm/23.02.7
#   sbatch benchmarks/piora_pareto.sbatch
# Useful variables (set them in the shell that runs sbatch):
#   STAGES="selftest env preflight roofline work"   a subset (quick first run)
#   LAUNCHES=8   launches per variant. Do NOT change it between resubmissions
#                of the same study (the runner refuses a changed plan).
#   FORCE=1      redo stages that are marked done
#   RETRY_FAILED=1  run launches that failed / timed out / failed the audit
#                again (they are otherwise kept for review; out-of-memory
#                launches are results and never retried)
# They are passed on by sbatch as ordinary environment variables, e.g.
#   STAGES="selftest env roofline" sbatch benchmarks/piora_pareto.sbatch
# Send back the printed tar.gz.

set -u

STAGES=${STAGES:-"selftest env preflight roofline work profile t6_main t2_main t1_main t6_compile collect"}
LAUNCHES=${LAUNCHES:-8}
WIDTH=${WIDTH:-1024}
MEASURED=${MEASURED:-20}        # after 5 warmup updates (25 per launch)
ROOFLINE_LAUNCHES=${ROOFLINE_LAUNCHES:-5}
WORKDIR=${WORKDIR:-/scratch/hatim1709/njord}   # contains sample_data/
VENV=${VENV:-/home/hatim1709/.venvs/njord-learning}
OUT=${OUT:-$WORKDIR/ckpt_pareto}
DRY_RUN=${DRY_RUN:-0}
FORCE=${FORCE:-0}
RETRY_FAILED=${RETRY_FAILED:-0}  # 1: run failed/timed-out launches again (old attempt kept)

die() { echo "ERROR: $*" >&2; exit 1; }

# --- where is the checkout? (under sbatch this file is a copy in the spool)
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." 2>/dev/null && pwd)"
if [ -n "${REPO:-}" ]; then :
elif [ -f "$here/benchmarks/pareto_design.py" ]; then REPO=$here
elif [ -f "${SLURM_SUBMIT_DIR:-.}/benchmarks/pareto_design.py" ]; then
    REPO=${SLURM_SUBMIT_DIR:-.}
else die "run from the checkout root (folder with benchmarks/), or set REPO=..."; fi
REPO="$(cd "$REPO" && pwd)"
DESIGN="$REPO/benchmarks/pareto_design.py"

# --- environment (a dry run only needs plain python)
if [ "$DRY_RUN" = 1 ]; then
    [ -f "$VENV/bin/activate" ] && source "$VENV/bin/activate"
else
    [ -f "$VENV/bin/activate" ] || die "virtual environment not found: $VENV"
    source "$VENV/bin/activate"
fi
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=offline
# torch.compile needs a C++ compiler; the gcc module on Piora is broken.
export CC=${CC:-/usr/bin/gcc}
export CXX=${CXX:-/usr/bin/g++}
[ -d "$WORKDIR" ] || die "WORKDIR not found: $WORKDIR"
mkdir -p "$OUT" || die "cannot create $OUT"
cd "$WORKDIR" || die "cannot enter $WORKDIR"

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
FAILED=""
ABORT=0

# The design is written once and checked on every resubmission, so that the
# analysis can tell exactly what was planned.
python "$DESIGN" --launches "$LAUNCHES" --dump > "$OUT/pareto_design.new.json" \
    || die "cannot read the design"
if [ -f "$OUT/pareto_design.json" ] && ! cmp -s "$OUT/pareto_design.json" "$OUT/pareto_design.new.json"; then
    die "the design (launches or code) differs from the one this study started with: $OUT/pareto_design.json. Use the same LAUNCHES and the same checkout, or choose a new OUT."
fi
mv -f "$OUT/pareto_design.new.json" "$OUT/pareto_design.json"

{
    echo "started   : $(date -u +%FT%TZ) on $(hostname)  (slurm job ${SLURM_JOB_ID:-none})"
    echo "checkout  : $REPO"
    echo "branch    : $(git -C "$REPO" branch --show-current)"
    echo "commit    : $(git -C "$REPO" rev-parse HEAD)"
    echo "dirty     : $(git -C "$REPO" status --porcelain | wc -l) changed files"
    echo "stages    : $STAGES"
    echo "launches  : $LAUNCHES per variant, $MEASURED measured updates, width $WIDTH"
    echo "output    : $OUT"
} | tee -a "$OUT/run_info.txt"
if [ -n "$(git -C "$REPO" status --porcelain)" ]; then
    echo "WARNING: the checkout has uncommitted changes; results are not tied to the commit above."
fi

finish() {
    echo
    echo "=== summary $(date -u +%FT%TZ)"
    for f in "$OUT"/t*/summary.md; do
        [ -f "$f" ] || continue
        echo; echo "--- $f"; cat "$f"
    done
    [ -f "$OUT/collected/collect_report.txt" ] && { echo; cat "$OUT/collected/collect_report.txt"; }
    if [ -n "$FAILED" ]; then echo; echo "STAGES THAT FAILED:$FAILED"; fi
    remaining=""
    for s in $STAGES; do
        [ "$s" = env ] && continue
        [ -f "$OUT/$s.done" ] || remaining="$remaining $s"
    done
    if [ "$DRY_RUN" != 1 ]; then
        tarball="$WORKDIR/ckpt_pareto_$STAMP.tar.gz"
        # allocator snapshots and anything over 50 MB stay out of the tarball
        find "$OUT" -type f \( -name '*.pickle' -o -size +50M \) -print > "$OUT/excluded_from_tarball.txt"
        tar czf "$tarball" --exclude-from="$OUT/excluded_from_tarball.txt" \
            -C "$(dirname "$OUT")" "$(basename "$OUT")" \
            && echo && echo "Results to send back: $tarball"
    fi
    if [ -z "$remaining" ] && [ -z "$FAILED" ]; then
        echo "ALL STAGES DONE"
    else
        echo "NOT FINISHED. Stages still open:${remaining:- (none, but some failed)}"
        echo "Resubmit the same command to continue (finished launches are kept)."
    fi
}
trap finish EXIT
trap 'exit 143' TERM INT

# run_stage NAME COMMAND... : skip finished stages, remember failures
run_stage() {
    local name=$1; shift
    if [ "$DRY_RUN" != 1 ] && [ -f "$OUT/$name.done" ] && [ "$FORCE" != 1 ]; then
        echo "[skip] stage $name already finished (FORCE=1 repeats it)"; return 0
    fi
    echo; echo "=== stage $name  $(date -u +%FT%TZ)"
    if "$@"; then
        [ "$DRY_RUN" = 1 ] || touch "$OUT/$name.done"
    else
        local rc=$?
        echo "[FAILED] stage $name (exit code $rc)"
        FAILED="$FAILED $name"
    fi
}

stage_selftest() {
    python "$REPO/benchmarks/forward_work.py" --selftest || return 1
    python "$REPO/benchmarks/roofline_probe.py" --selftest || return 1
}

stage_env() {
    local dir="$OUT/env/$STAMP"; mkdir -p "$dir"
    {
        echo "date: $(date -u +%FT%TZ)"; echo "host: $(hostname)"
        echo "slurm job: ${SLURM_JOB_ID:-none}"; echo "user: $USER"
        echo "python: $(python --version 2>&1) ($(command -v python))"
    } > "$dir/basic.txt"
    nvidia-smi > "$dir/nvidia-smi.txt" 2>&1
    nvidia-smi -q > "$dir/nvidia-smi-q.txt" 2>&1           # clocks, power, ECC, throttle reasons
    nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv > "$dir/gpu-processes.csv" 2>&1
    pip freeze > "$dir/pip-freeze.txt" 2>&1
    lscpu > "$dir/lscpu.txt" 2>&1
    free -h > "$dir/free.txt" 2>&1
    [ -n "${SLURM_JOB_ID:-}" ] && scontrol show job "$SLURM_JOB_ID" > "$dir/scontrol-job.txt" 2>&1
    git -C "$REPO" log -1 --format='%H %an %ad %s' > "$dir/git-fork.txt" 2>&1
    git -C "$REPO" status --porcelain >> "$dir/git-fork.txt" 2>&1
    for project in "$HOME/njord-dphpc"; do
        [ -d "$project/.git" ] && git -C "$project" log -1 --format='%H %s' > "$dir/git-project.txt" 2>&1
    done
    python - <<'PY' > "$dir/torch.txt" 2>&1
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("cudnn", torch.backends.cudnn.version())
print("device", torch.cuda.get_device_name(), torch.cuda.get_device_properties(0))
print("tf32 matmul", torch.backends.cuda.matmul.allow_tf32)
PY
    echo "environment recorded in $dir"
}

stage_preflight() {
    python "$REPO/benchmarks/preflight.py" --workdir "$WORKDIR" 2>&1 \
        | tee "$OUT/preflight.txt"
    local rc=${PIPESTATUS[0]}
    if [ "$rc" = 2 ]; then
        touch "$OUT/compile_unavailable"
        echo "torch.compile unavailable: stage t6_compile will be skipped."
        return 0
    fi
    rm -f "$OUT/compile_unavailable"
    [ "$rc" = 0 ] || { echo "Blocking problem, stopping."; ABORT=1; }
    return "$rc"
}

stage_roofline() {
    mkdir -p "$OUT/roofline"
    local i
    for i in $(seq 1 "$ROOFLINE_LAUNCHES"); do
        python "$REPO/benchmarks/roofline_probe.py" --require_gpu --seed "$i" \
            --output "$OUT/roofline/roofline_$i.json" \
            | tee "$OUT/roofline/roofline_$i.txt" || return 1
    done
}

stage_work() {
    mkdir -p "$OUT/work"
    python "$REPO/benchmarks/forward_work.py" --workdir "$WORKDIR" \
        --output_dir "$OUT/work" --width "$WIDTH" --steps 1 --policy off \
        2>&1 | tee "$OUT/work/forward_work.log"
    return "${PIPESTATUS[0]}"
}

stage_profile() {
    mkdir -p "$OUT/profile"
    python "$REPO/benchmarks/profile_peak.py" --workdir "$WORKDIR" \
        --output_dir "$OUT/profile" --width "$WIDTH" || return 1
    # per-operation GPU time table (nothing was recorded on the student cluster)
    python "$REPO/benchmarks/profile_peak.py" --workdir "$WORKDIR" \
        --output_dir "$OUT/profile" --width "$WIDTH" --kernels_only
}

# stage_bench NAME : one benchmark session, resumed if it exists
stage_bench() {
    local name=$1 steps variants seed dry="" retry=""
    if [ "$name" = t6_compile ] && [ -f "$OUT/compile_unavailable" ]; then
        echo "skipped: torch.compile is unavailable here (see preflight.txt)"; return 0
    fi
    steps=$(python "$DESIGN" --steps "$name") || return 1
    variants=$(python "$DESIGN" --variants "$name") || return 1
    seed=$(python "$DESIGN" --seed "$name") || return 1
    [ "$DRY_RUN" = 1 ] && dry="--dry_run"
    [ "$RETRY_FAILED" = 1 ] && retry="--retry_failed"
    # shellcheck disable=SC2086  (variants is a word list)
    python "$REPO/benchmarks/run_ckpt_policy_benchmark.py" \
        --workdir "$WORKDIR" --session_dir "$OUT/$name" \
        --width "$WIDTH" --steps "$steps" --launches "$LAUNCHES" \
        --measured "$MEASURED" --seed "$seed" $retry --policies $variants $dry
}

stage_collect() {
    python "$REPO/benchmarks/pareto_collect.py" --root "$OUT" \
        --output_dir "$OUT/collected" --design_launches "$LAUNCHES"
}

for stage in $STAGES; do
    [ "$ABORT" = 1 ] && break
    case "$stage" in
        selftest)   run_stage selftest stage_selftest ;;
        env)        FORCE_SAVE=$FORCE; FORCE=1; run_stage env stage_env; FORCE=$FORCE_SAVE ;;
        preflight)  run_stage preflight stage_preflight ;;
        roofline)   run_stage roofline stage_roofline ;;
        work)       run_stage work stage_work ;;
        profile)    run_stage profile stage_profile ;;
        t6_main|t2_main|t1_main|t6_compile) run_stage "$stage" stage_bench "$stage" ;;
        collect)    FORCE_SAVE=$FORCE; FORCE=1; run_stage collect stage_collect; FORCE=$FORCE_SAVE ;;
        *) die "unknown stage '$stage' (see the header of this file)" ;;
    esac
done

[ -z "$FAILED" ]
