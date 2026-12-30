"""
Single-GPU benchmark of the gradient checkpointing policies.

For every policy in {off, unroll, internal, unroll+internal} (others with
--policies; see neural_lam/checkpointing.py) this script trains GraphEFM for a
few updates in a FRESH Python process, and compares time and GPU memory per
training update.

What it does
------------
1. Builds a plan: `--launches` repeats, each containing every policy once, in
   random order inside each repeat (so slow drifts of the GPU do not favour a
   policy). The repeat index pairs the launches of different policies.
2. Starts `python -m neural_lam.train_model ...` once per launch. Training
   writes `step-measurements-*.csv` (see StepMeasurements in train_model.py);
   the script collects that file and the log into one folder per launch.
3. Audits each launch: the CSV must have the right number of rows, record the
   requested policy, and show the expected amount of recomputation (the event
   counters, see `infer_layer_executions`). A policy that silently did not take
   effect would otherwise produce plausible but meaningless numbers.
4. Summarizes per policy: mean update time with a 95% bootstrap interval over
   launch means, peak allocated/reserved memory, and paired time/memory ratios
   against `off`, following docs/benchmarking.md of the project repository.

Out-of-memory launches are recorded (status "oom") and the sweep continues:
"this policy does not fit" is a result. Any other failure is recorded too.

Shared reference workload
-------------------------
All tracks of the project measure on the same workload (GraphEFM, hierarchical
graph, d=1024, T=2, bf16, CRPS 0, latent 16). Before anything starts, this
script compares its training command with the project's
experiments/reference_workload.py (the same `compare` that its `--check` uses)
and refuses to run if the workload differs. The checkpoint policy is the study
setting here, so `--ckpt_policy` is left out of that comparison. The file is
found automatically in ~/njord-dphpc, or pass `--reference PATH`.

It never edits source files and needs exactly one visible GPU.
Run `--dry_run` first to see the plan and commands without starting anything
(it also runs the reference check and needs neither a GPU nor torch).
"""

# Standard library
import argparse
import contextlib
import csv
import importlib.metadata
import importlib.util
import io
import json
import os
import random
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

POLICIES = ("off", "unroll", "internal", "unroll+internal")
# Removed from train_model: never the best choice in the finished studies.
# Known here only to read the results of those studies; not run any more.
REMOVED_POLICIES = ("selective", "unroll+selective", "latent+selective")
# Latent cut (GraphEFM only): step-level checkpointing in two blocks per step,
# encoder | decoder. Same layer recomputation as the unroll counterparts, so
# layer_calls/layer_blocks are identical; unroll_blocks counts 2 per step.
LATENT_POLICIES = ("latent", "latent+internal")
RUN_POLICIES = POLICIES + LATENT_POLICIES
ALL_POLICIES = RUN_POLICIES + REMOVED_POLICIES
COMPILE_SUFFIX = "+compile"
WARMUP = 5  # fixed in StepMeasurements (train_model.py)


def parse_variant(label):
    """
    Split a variant label into its settings.

    A variant is a checkpoint policy plus optional extras:
      "unroll"             policy only
      "unroll@k3"          step checkpointing for the FIRST 3 forecast steps
                           only (--ckpt_unroll_steps 3); needs base "unroll"
                           or "latent" ("latent@k3")
      "off+compile"        policy with --compile_layers
      "unroll@k3+compile"  both
    Returns {"base": str, "k": int or None, "compile": bool}. Raises
    ValueError for anything else. Plain policy names are valid variants, so
    existing commands and result files keep working.
    """
    text = str(label)
    compiled = text.endswith(COMPILE_SUFFIX)
    if compiled:
        text = text[: -len(COMPILE_SUFFIX)]
    k = None
    if "@k" in text:
        text, _, digits = text.rpartition("@k")
        if not digits.isdigit() or int(digits) < 1:
            raise ValueError(
                f"'{label}': @k needs a whole number of steps >= 1"
            )
        k = int(digits)
        if text not in ("unroll", "latent"):
            raise ValueError(
                f"'{label}': partial step checkpointing (@k) is only "
                "defined for the base policies 'unroll' and 'latent'"
            )
    if text not in ALL_POLICIES:
        raise ValueError(
            f"'{label}': unknown policy '{text}', choose from {ALL_POLICIES}"
        )
    return {"base": text, "k": k, "compile": compiled}


def variant_type(label):
    """argparse type for variant labels"""
    try:
        parse_variant(label)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None
    return label


def safe_name(label):
    """Variant label as a file-name fragment"""
    return "".join(c if c.isalnum() else "-" for c in label)


BOOTSTRAP_DRAWS = 10_000
SUMMARY_FIELDS = (
    "policy",
    "launches_completed",
    "launches_planned",
    "mean_ms",
    "mean_ms_ci_low",
    "mean_ms_ci_high",
    "peak_allocated_mib_max",
    "peak_allocated_mib_mean",
    "peak_reserved_mib_max",
    "time_ratio_vs_off",
    "time_ratio_ci_low",
    "time_ratio_ci_high",
    "memory_ratio_vs_off",
)
LAUNCH_FIELDS = (
    "run",
    "repeat",
    "policy",
    "width",
    "forecast_steps",
    "status",
    "returncode",
    "measured_steps",
    "mean_ms",
    "median_ms",
    "stdev_ms",
    "peak_allocated_mib",
    "peak_reserved_mib",
    "layer_calls",
    "layer_blocks",
    "unroll_blocks",
    "layer_executions_plain_forward",
    "max_rel_loss_diff_vs_off",
    "audit_problems",
    "process_seconds",
)

# Same training setup as the existing width study of the project repository
# (experiments/run_width_study.py), so results are comparable with it.
# Options that this script sweeps or sets itself are added in training_args.
COMMON = shlex.split("""
--config_path sample_data/global_ocean_1.yaml
--model graph_efm --graph global_hierarchical_graph
--latent_dim 16 --processor_layers 3 --encoder_processor_layers 1
--prior_processor_layers 1 --hidden_layers 1 --input_steps 2
--batch_size 1 --num_workers 1 --precision bf16-mixed --num_nodes 1
--seed 42 --optimizer adamw --lr 0.001 --min_lr 0.001
--kl_beta 0.1 --crps_weight 0
--ar_steps_eval 2 --val_steps_to_log 1 2
--limit_val_batches 0 --num_sanity_val_steps 0
""")


# Data scale of the study. "1deg" is the shared reference workload (sample
# data in --workdir). "0p25" is the 0.25 degree data of the project (Piora:
# /scratch/hatim1709/njord/data_0p25), run with the model of the team's 0.25
# degree training jobs (experiments/results/2026-11-24-second-phase-0p25):
# width 256 (grid/mesh 128, edge 32 = width/8), 6 processor layers, latent
# dimension = width (the model default; the 1 degree workload uses 16), graph
# global_cluster_analysis. No shared reference exists for it, so the reference
# check is skipped there and the settings below are the record.
SCALES = ("1deg", "0p25")
DEFAULT_DATA_0P25 = "/scratch/hatim1709/njord/data_0p25"
DEFAULT_WIDTH = {"1deg": 1024, "0p25": 256}


def setting_flags(scale, data_dir, non_deterministic, width):
    """
    train_model flags that the data scale and the determinism setting add to
    COMMON (argparse keeps the last occurrence of a flag, so these override).
    """
    flags = []
    if scale == "0p25":
        config = Path(data_dir or DEFAULT_DATA_0P25) / "configs"
        flags += [
            "--config_path",
            str(config / "analysis_ocean.yaml"),
            "--graph",
            "global_cluster_analysis",
            "--processor_layers",
            "6",
            "--latent_dim",
            str(width),
            "--hidden_dim_edge",
            str(width // 8),
        ]
    if non_deterministic:
        flags.append("--non_deterministic")
    return shlex.join(flags)


# ---------------------------------------------------------------- planning


def build_plan(policies, launches, seed):
    """
    List of launches. Each repeat holds all policies once, in an order that is
    shuffled per repeat (blocked randomization). Reproducible through `seed`.
    """
    rng = random.Random(seed)
    plan = []
    for repeat in range(1, launches + 1):
        order = list(policies)
        rng.shuffle(order)
        for policy in order:
            plan.append(
                {
                    "run": f"{len(plan) + 1:02d}_{safe_name(policy)}"
                    f"_r{repeat}",
                    "repeat": repeat,
                    "policy": policy,
                }
            )
    return plan


def run_length(measured):
    """
    (epochs, batches per epoch) giving `WARMUP + measured` updates. The
    reference short run (5 warmup + 20 measured = 25 updates) is 5 x 5, exactly
    as `reference_workload.py --short` prints it. Other multiples of 5 use
    epochs of 5 batches too: the sample data holds only 6 training samples at
    T=6, so one longer epoch would end early (found 2026-12-18); other lengths
    use one epoch.
    """
    total = WARMUP + measured
    return (total // 5, 5) if total % 5 == 0 else (1, total)


def training_args(width, steps, policy, measured, extra_args=""):
    """
    Command-line arguments of neural_lam.train_model for one launch.
    Widths follow the width study: D / D/2 / D/2 / D/4 for the main, grid,
    mesh-node and edge features. `WARMUP + measured` updates in total.
    """
    epochs, batches = run_length(measured)
    args = list(COMMON)
    args += ["--hidden_dim", str(width)]
    args += ["--hidden_dim_grid", str(width // 2)]
    args += ["--hidden_dim_mesh_nodes", str(width // 2)]
    args += ["--hidden_dim_edge", str(width // 4)]
    args += ["--ar_steps_train", str(steps)]
    args += ["--epochs", str(epochs)]
    args += ["--limit_train_batches", str(batches)]
    # No checkpoint files: every launch would leave about 1.7 GB (width 1024)
    # of weights and optimizer state in saved_models/ and fill the disk.
    args += ["--no_checkpoints"]
    variant = parse_variant(policy)
    args += ["--ckpt_policy", variant["base"]]
    if variant["k"] is not None:
        args += ["--ckpt_unroll_steps", str(variant["k"])]
    # Both spelled out: train_model compiles by default
    args += [
        "--compile_layers" if variant["compile"] else "--no-compile_layers"
    ]
    extra = shlex.split(extra_args)
    if "--non_deterministic" not in extra:
        # This benchmark's own default, as in the finished studies
        args += ["--deterministic", "on"]
    return args + extra


# ------------------------------------------------- reference workload check

REFERENCE_NAME = "reference_workload.py"


def find_reference(explicit, source):
    """
    Locate experiments/reference_workload.py of the project repository
    (njord-dphpc). Order: --reference, $NJORD_REFERENCE_WORKLOAD, the project
    checkout around a submodule checkout (<project>/external/njord), and
    ~/njord-dphpc. Returns a Path or None.
    """
    parents = Path(source).resolve().parents
    candidates = [
        explicit,
        os.environ.get("NJORD_REFERENCE_WORKLOAD"),
        (
            parents[1] / "experiments" / REFERENCE_NAME
            if len(parents) > 1
            else None
        ),
        Path.home() / "njord-dphpc" / "experiments" / REFERENCE_NAME,
    ]
    for candidate in candidates:
        if candidate and Path(candidate).expanduser().is_file():
            return Path(candidate).expanduser().resolve()
    return None


def load_reference(path):
    """Import reference_workload.py (standard library only) from its path"""
    spec = importlib.util.spec_from_file_location(
        "reference_workload", str(path)
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def without_flag(tokens, flag):
    """`tokens` without `flag` and its value (a value never starts with --)"""
    kept, index = [], 0
    while index < len(tokens):
        if tokens[index] == flag:
            index += 1
            if index < len(tokens) and not tokens[index].startswith("--"):
                index += 1
            continue
        kept.append(tokens[index])
        index += 1
    return kept


def check_reference(module, args, policy):
    """
    Compare the command of one launch with the project's reference workload.
    Returns (same_workload, report_text). The checkpoint policy is this
    benchmark's study setting, so --ckpt_policy is left out of the comparison.
    """
    candidate = training_args(
        args.width, args.steps, policy, args.measured, args.extra_args
    )
    # Study settings of this benchmark, not part of the workload
    for flag in (
        "--ckpt_policy",
        "--ckpt_unroll_steps",
        "--compile_layers",
        "--no-compile_layers",
        "--deterministic",
        "--non_deterministic",
        "--no_checkpoints",  # only keeps the disk free, no effect on timing
    ):
        candidate = without_flag(candidate, flag)
    try:
        reference = module.reference_args(
            args.width,
            args.steps,
            checkpointing=False,
            short=WARMUP + args.measured == 25,
        )
    except ValueError as error:  # e.g. a width that is not a multiple of 4
        return False, f"Cannot build the reference command: {error}"
    result = module.compare(candidate, reference=reference)
    # The reference warns that leaving out --grad_checkpointing still
    # checkpoints multi-step runs at the pinned commit. Here --ckpt_policy
    # decides, and the audit of the event counters proves what really ran.
    result["notes"] = [
        note
        for note in result["notes"]
        if not note.startswith("No --grad_checkpointing")
    ]
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        module.print_report(result)
    text = (
        buffer.getvalue().rstrip()
        + "\nCheckpointing is set by --ckpt_policy (not --grad_checkpointing);"
        " every launch is audited with the event counters."
        + (
            "\n--non_deterministic is a study setting and left out of this "
            "comparison; the reference runs are deterministic, so ratios "
            "to them are NOT like for like."
            if "--non_deterministic" in args.extra_args
            else ""
        )
    )
    return not result["workload"], text


# ------------------------------------------------------------------ audit


def infer_layer_executions(policy, counts, forecast_steps):
    """
    Check the event counters of one update against what the policy implies
    and return (N, problems). N is the number of GNN layer executions of a
    plain forward pass, recovered from the counters; it must be the same for
    all policies, because the model and its work are the same.

    Counters (checkpointing.py), with N = layer executions in a plain forward:
      off              layer_calls = N      blocks 0           unroll 0
      unroll           layer_calls = 2N     blocks 0           unroll = steps
      internal         layer_calls = 2N     blocks N           unroll 0
      unroll+internal  layer_calls = 3N     blocks 2N          unroll = steps
      latent           as unroll, but unroll_blocks = 2 * steps (two per step)
      latent+internal  as unroll+internal, unroll_blocks = 2 * steps
    (A checkpointed region is executed once in the forward pass and once more
    when backward needs its internals; nested regions repeat the inner one.)
    """
    calls = counts["layer_calls"]
    blocks = counts["layer_blocks"]
    unrolls = counts["unroll_blocks"]
    variant = parse_variant(policy)
    if variant["k"] is not None:
        # Partial unroll: only the first k of T steps run twice. Every step
        # has the same number of layer executions (N / T; 21 per step in the
        # reference model), so calls = N + k * N / T = N * (T + k) / T.
        k = variant["k"]
        if not 1 <= k < forecast_steps:
            return None, [f"@k{k} needs 1 <= k < {forecast_steps} steps"]
        if calls == 0 or (calls * forecast_steps) % (forecast_steps + k):
            return None, [
                f"layer_calls={calls} does not fit {k} of "
                f"{forecast_steps} steps checkpointed"
            ]
        n = calls * forecast_steps // (forecast_steps + k)
        problems = []
        if blocks != 0:
            problems.append(f"layer_blocks={blocks}, expected 0")
        # The latent cut starts two blocks per checkpointed step
        blocks_per_step = 2 if variant["base"] == "latent" else 1
        if unrolls != blocks_per_step * k:
            problems.append(
                f"unroll_blocks={unrolls}, expected {blocks_per_step * k}"
            )
        return n, problems
    divisor, block_factor, unroll_expected = {
        "off": (1, 0, 0),
        "unroll": (2, 0, forecast_steps),
        "internal": (2, 1, 0),
        "unroll+internal": (3, 2, forecast_steps),
        "selective": (2, 1, 0),
        "unroll+selective": (3, 2, forecast_steps),
        # two step-level blocks per step (encoder, decoder), same layer runs
        "latent": (2, 0, 2 * forecast_steps),
        "latent+internal": (3, 2, 2 * forecast_steps),
        "latent+selective": (3, 2, 2 * forecast_steps),
    }[variant["base"]]
    problems = []
    if calls % divisor or calls == 0:
        return None, [f"layer_calls={calls} not a multiple of {divisor}"]
    n = calls // divisor
    if blocks != block_factor * n:
        problems.append(f"layer_blocks={blocks}, expected {block_factor * n}")
    if unrolls != unroll_expected:
        problems.append(f"unroll_blocks={unrolls}, expected {unroll_expected}")
    return n, problems


def compile_log_problem(log_path, want_compile):
    """
    Check the training log for the line that train_model prints when
    --compile_layers is on ("torch.compile: <n> GNN layers compiled").
    The event counters cannot show this, because the counters stay in
    ordinary Python (compile_layers.py). Returns a problem text or None.
    """
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    marker = "torch.compile: "
    found = [
        line[line.index(marker) :]
        for line in text.splitlines()
        if marker in line and "GNN layers compiled" in line
    ]
    if want_compile and not found:
        return "compile requested but the log has no 'GNN layers compiled'"
    if want_compile:
        count = found[0][len(marker) :].split()[0]
        if not count.isdigit() or int(count) == 0:
            return f"compile requested but '{found[0]}' compiled no layers"
    if not want_compile and found:
        return "compile not requested but the log reports compiled layers"
    return None


def audit_launch(rows, item, width, steps, measured):
    """
    Validate the rows of one step-measurements CSV (list of dicts).
    Returns (measured_rows, counts, problems).
    """
    problems = []
    policy = item["policy"]
    if len(rows) != WARMUP + measured:
        problems.append(f"{len(rows)} rows, expected {WARMUP + measured}")
    for index, row in enumerate(rows, 1):
        expected_phase = "warmup" if index <= WARMUP else "measured"
        if int(row["step"]) != index or row["phase"] != expected_phase:
            problems.append(f"unexpected step/phase at row {index}")
            break
    base = parse_variant(policy)["base"]
    if any(row["ckpt_policy"] != base for row in rows):
        problems.append("recorded ckpt_policy differs from the requested one")
    want_unroll = base.startswith(("unroll", "latent"))
    # Recorded per-layer mode: "True", "False" or "selective"
    want_internal = {
        "internal": "True",
        "unroll+internal": "True",
        "selective": "selective",
        "unroll+selective": "selective",
        "latent+internal": "True",
        "latent+selective": "selective",
    }.get(base, "False")
    if any((row["checkpointing"] == "True") != want_unroll for row in rows):
        problems.append("step-level checkpointing flag does not match policy")
    if any(row["internal_ckpt"] != want_internal for row in rows):
        problems.append("per-layer checkpointing flag does not match policy")

    measured_rows = rows[WARMUP:]
    count_keys = ("layer_calls", "layer_blocks", "unroll_blocks")
    per_update = {
        tuple(int(row[key]) for key in count_keys) for row in measured_rows
    }
    if len(per_update) != 1:
        problems.append("event counters differ between measured updates")
    counts = dict(zip(count_keys, sorted(per_update)[0])) if per_update else {}
    if counts:
        _, count_problems = infer_layer_executions(policy, counts, steps)
        problems += count_problems
    return measured_rows, counts, problems


# --------------------------------------------------------------- statistics


def bootstrap_ci(values, statistic, seed, draws=BOOTSTRAP_DRAWS):
    """
    95% percentile bootstrap interval of statistic(sample), resampling whole
    launches with replacement. `values` is a list; statistic maps a list to a
    number. With fewer than two values no interval can be given.
    """
    if len(values) < 2:
        return None, None
    rng = random.Random(seed)
    stats = sorted(
        statistic([rng.choice(values) for _ in values]) for _ in range(draws)
    )
    return stats[int(0.025 * draws)], stats[int(0.975 * draws) - 1]


def summarize(launches, policies, planned, seed):
    """
    Per-policy summary rows from the launch records (dicts, numbers as float).
    Time is summarized as the mean of launch means with a bootstrap interval;
    the ratio to `off` is the ratio of mean times over matched repeats
    (aggregate the costs first, then take the ratio).
    """
    done = [r for r in launches if r["status"] == "completed"]
    by_policy = {
        p: {r["repeat"]: r for r in done if r["policy"] == p} for p in policies
    }
    rows = []
    for policy in policies:
        runs = by_policy[policy]
        row = dict.fromkeys(SUMMARY_FIELDS)
        row.update(
            policy=policy,
            launches_completed=len(runs),
            launches_planned=planned,
        )
        if runs:
            times = [r["mean_ms"] for r in runs.values()]
            low, high = bootstrap_ci(times, statistics.mean, seed)
            row.update(
                mean_ms=statistics.mean(times),
                mean_ms_ci_low=low,
                mean_ms_ci_high=high,
                peak_allocated_mib_max=max(
                    r["peak_allocated_mib"] for r in runs.values()
                ),
                peak_allocated_mib_mean=statistics.mean(
                    r["peak_allocated_mib"] for r in runs.values()
                ),
                peak_reserved_mib_max=max(
                    r["peak_reserved_mib"] for r in runs.values()
                ),
            )
        reference = by_policy.get("off", {})
        paired = sorted(set(runs) & set(reference))
        if policy != "off" and paired:
            pairs = [
                (runs[k]["mean_ms"], reference[k]["mean_ms"]) for k in paired
            ]
            ratio = lambda sample: (  # noqa: E731
                sum(a for a, _ in sample) / sum(b for _, b in sample)
            )
            low, high = bootstrap_ci(pairs, ratio, seed + 1)
            row.update(
                time_ratio_vs_off=ratio(pairs),
                time_ratio_ci_low=low,
                time_ratio_ci_high=high,
                memory_ratio_vs_off=(
                    sum(runs[k]["peak_allocated_mib"] for k in paired)
                    / sum(reference[k]["peak_allocated_mib"] for k in paired)
                ),
            )
        rows.append(row)
    return rows


def markdown_table(rows):
    """Readable summary table (plain markdown)"""

    def fmt(value, digits=1):
        return "-" if value is None else f"{value:.{digits}f}"

    lines = [
        "| policy | done | mean ms [95% CI] | peak alloc MiB (max) | "
        "time vs off [95% CI] | memory vs off |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        interval = (
            f" [{fmt(r['mean_ms_ci_low'])}, {fmt(r['mean_ms_ci_high'])}]"
            if r["mean_ms_ci_low"] is not None
            else ""
        )
        ratio_interval = (
            f" [{fmt(r['time_ratio_ci_low'], 3)}, "
            f"{fmt(r['time_ratio_ci_high'], 3)}]"
            if r["time_ratio_ci_low"] is not None
            else ""
        )
        lines.append(
            f"| {r['policy']} | {r['launches_completed']}/"
            f"{r['launches_planned']} | {fmt(r['mean_ms'])}{interval} | "
            f"{fmt(r['peak_allocated_mib_max'], 0)} | "
            f"{fmt(r['time_ratio_vs_off'], 3)}{ratio_interval} | "
            f"{fmt(r['memory_ratio_vs_off'], 3)} |"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- launching


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def capture(command, **kwargs):
    """Run a short command and return its output; never raises"""
    try:
        done = subprocess.run(
            command, text=True, capture_output=True, timeout=30, **kwargs
        )
        return {"returncode": done.returncode, "stdout": done.stdout}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"error": str(error)}


def torch_version():
    """Installed torch version, or None (read without importing torch)"""
    try:
        return importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return None


def provenance(source, reference_path=None):
    """Read-only record of the code and hardware that produced the results"""
    git = ["git", "-C", str(source)]
    record = {
        "time": utcnow(),
        "python": sys.version,
        "torch": torch_version(),
        "source": str(source),
        "git_sha": capture(git + ["rev-parse", "HEAD"]),
        "git_branch": capture(git + ["branch", "--show-current"]),
        "git_status": capture(git + ["status", "--porcelain"]),
        "reference_workload_file": (
            str(reference_path) if reference_path else None
        ),
    }
    if reference_path:  # project repository (njord-dphpc) that defines it
        project = ["git", "-C", str(Path(reference_path).parent)]
        record["project_git_sha"] = capture(project + ["rev-parse", "HEAD"])
        record["project_git_status"] = capture(
            project + ["status", "--porcelain"]
        )
    return {
        **record,
        "gpu": capture(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv",
            ]
        ),
        "hostname": os.uname().nodename,
    }


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def ran_out_of_memory(log_path):
    """Whether the tail of a log shows a CUDA out-of-memory error"""
    with Path(log_path).open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        handle.seek(max(0, handle.tell() - 400_000))
        tail = handle.read().decode("utf-8", errors="replace").lower()
    return "out of memory" in tail or "outofmemoryerror" in tail


def free_gib(path):
    """Free disk space (GiB) of the file system that holds `path`"""
    return shutil.disk_usage(path).free / 2**30


def disk_problem(paths, minimum_gib):
    """Message if any of the folders has less than `minimum_gib` GiB free"""
    for path in paths:
        free = free_gib(path)
        if free < minimum_gib:
            return (
                f"only {free:.1f} GiB free on the disk of {path} (minimum "
                f"{minimum_gib:g}); stopping before the next launch so that "
                "the disk does not fill up. Free space and resubmit the same "
                "command, finished launches are kept."
            )
    return None


def stop(process):
    """Stop a child and everything it started"""
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def run_launch(item, args, session):
    """
    Run one fresh training process, collect its CSV and log, audit and
    summarize it. Returns the launch record (a dict of LAUNCH_FIELDS).
    """
    run_dir = session / item["run"]
    run_dir.mkdir()
    command = [sys.executable, "-m", args.train_module] + training_args(
        args.width, args.steps, item["policy"], args.measured, args.extra_args
    )
    (run_dir / "command.txt").write_text(
        shlex.join(command) + "\n", encoding="utf-8"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(args.source)]
        + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    env.setdefault("WANDB_MODE", "offline")
    # The logger's offline run folder goes into a scratch folder of this
    # launch that is deleted afterwards, not into the work folder.
    scratch = run_dir / "scratch"
    scratch.mkdir()
    env["WANDB_DIR"] = str(scratch)

    workdir = Path(args.workdir)
    before = set(workdir.glob("step-measurements-*.csv"))
    record = dict.fromkeys(LAUNCH_FIELDS)
    record.update(
        run=item["run"],
        repeat=item["repeat"],
        policy=item["policy"],
        width=args.width,
        forecast_steps=args.steps,
    )
    started = time.time()
    log_path = run_dir / "train.log"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=workdir,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            process.wait(timeout=args.timeout)
            record["returncode"] = process.returncode
        except subprocess.TimeoutExpired:
            stop(process)
            record["status"] = "timeout"
        except BaseException:
            stop(process)
            raise
    record["process_seconds"] = round(time.time() - started, 1)
    shutil.rmtree(scratch, ignore_errors=True)

    new_csvs = sorted(set(workdir.glob("step-measurements-*.csv")) - before)
    for path in new_csvs:  # keep each launch's CSV with its log
        path.replace(run_dir / path.name)
    if record["status"] == "timeout":
        return record
    if record["returncode"] != 0:
        record["status"] = "oom" if ran_out_of_memory(log_path) else "failed"
        return record
    if len(new_csvs) != 1:
        record["status"] = "failed"
        record["audit_problems"] = f"{len(new_csvs)} measurement CSVs found"
        return record

    rows = read_csv(run_dir / new_csvs[0].name)
    measured_rows, counts, problems = audit_launch(
        rows, item, args.width, args.steps, args.measured
    )
    problem = compile_log_problem(
        log_path, parse_variant(item["policy"])["compile"]
    )
    if problem:
        problems.append(problem)
    times = [float(r["step_ms"]) for r in measured_rows]
    record.update(
        status="completed" if not problems else "audit_failed",
        measured_steps=len(times),
        audit_problems="; ".join(problems) or None,
        **counts,
    )
    if times:
        record.update(
            mean_ms=statistics.mean(times),
            median_ms=statistics.median(times),
            stdev_ms=statistics.stdev(times) if len(times) > 1 else 0.0,
            peak_allocated_mib=max(
                float(r["allocated_mib"]) for r in measured_rows
            ),
            peak_reserved_mib=max(
                float(r["reserved_mib"]) for r in measured_rows
            ),
        )
    if counts:
        n, _ = infer_layer_executions(item["policy"], counts, args.steps)
        record["layer_executions_plain_forward"] = n
    record["_losses"] = [r["loss"] for r in rows]
    if record["status"] == "completed" and not args.keep_logs:
        # What the plots need is in launches.csv and the measurement CSV; the
        # log was only needed for the checks above, which have passed.
        size = log_path.stat().st_size
        log_path.unlink()
        (run_dir / "log_removed.txt").write_text(
            f"train.log ({size} bytes) deleted after the launch passed its "
            "audit; use --keep_logs to keep it.\n",
            encoding="utf-8",
        )
    return record


def add_loss_comparison(records):
    """
    Informational check that checkpointing does not change training: the loss
    of every update is compared with the `off` launch of the same repeat (same
    seed and data order). Small differences are expected on a GPU; large ones
    deserve a look. Stores the largest relative difference per launch.
    """
    reference = {
        r["repeat"]: r["_losses"]
        for r in records
        if r["policy"] == "off" and r.get("_losses")
    }
    for record in records:
        losses, ref = record.get("_losses"), reference.get(record["repeat"])
        if not losses or not ref or record["policy"] == "off":
            continue
        try:
            diffs = [
                abs(float(a) - float(b)) / max(abs(float(b)), 1e-12)
                for a, b in zip(losses, ref)
            ]
        except ValueError:  # an empty loss column
            continue
        record["max_rel_loss_diff_vs_off"] = max(diffs)


def consistency_problems(records):
    """Session-level audit: every policy must see the same plain forward"""
    sizes = {
        r["layer_executions_plain_forward"]
        for r in records
        if r["status"] == "completed"
        and r["layer_executions_plain_forward"] is not None
    }
    if len(sizes) > 1:
        return [f"inconsistent layer executions per forward pass: {sizes}"]
    return []


def write_results(session, records, args, policies, planned_per_policy):
    """Write launches.csv, summary.csv/json/md for the records so far"""
    clean = [
        {k: v for k, v in r.items() if not k.startswith("_")} for r in records
    ]
    with (session / "launches.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=LAUNCH_FIELDS, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(clean)
    numeric = []
    for r in clean:  # CSV gives strings back when re-analysing; use floats
        r = dict(r)
        for key in ("mean_ms", "peak_allocated_mib", "peak_reserved_mib"):
            r[key] = float(r[key]) if r[key] not in (None, "") else None
        r["repeat"] = int(r["repeat"])
        numeric.append(r)
    rows = summarize(numeric, policies, planned_per_policy, args.seed)
    with (session / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    problems = consistency_problems(clean)
    (session / "summary.json").write_text(
        json.dumps({"summary": rows, "session_problems": problems}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    (session / "summary.md").write_text(markdown_table(rows), encoding="utf-8")
    return rows, problems


# ------------------------------------------------------------------ resuming

INT_FIELDS = (
    "repeat",
    "width",
    "forecast_steps",
    "returncode",
    "measured_steps",
    "layer_calls",
    "layer_blocks",
    "unroll_blocks",
    "layer_executions_plain_forward",
)
FLOAT_FIELDS = (
    "mean_ms",
    "median_ms",
    "stdev_ms",
    "peak_allocated_mib",
    "peak_reserved_mib",
    "max_rel_loss_diff_vs_off",
    "process_seconds",
)
FINAL_STATUSES = ("completed", "oom")


def typed_record(row):
    """A launches.csv row (strings) back as a launch record (numbers)"""
    record = {k: (None if row.get(k) in (None, "") else row[k]) for k in row}
    for key in INT_FIELDS:
        if record.get(key) is not None:
            record[key] = int(float(record[key]))
    for key in FLOAT_FIELDS:
        if record.get(key) is not None:
            record[key] = float(record[key])
    return record


def launch_losses(run_dir):
    """Loss column of the measurement CSV kept in a launch folder, or None"""
    files = sorted(Path(run_dir).glob("step-measurements-*.csv"))
    if len(files) != 1:
        return None
    return [r["loss"] for r in read_csv(files[0])]


def set_aside_old_attempts(session, run):
    """
    Rename an existing launch folder (an interrupted or failed attempt) so
    that the new attempt starts clean and the old evidence is kept.
    """
    folder = Path(session) / run
    if not folder.exists():
        return
    number = 1
    while (Path(session) / f"{run}.attempt-{number}").exists():
        number += 1
    folder.rename(Path(session) / f"{run}.attempt-{number}")


def resume_session(session, plan, args, reference_path):
    """
    Validate that an existing session can be continued and return its
    finished launches ({run name: record}).

    Refuses when the plan, the workload settings or the checked-out code
    differ from the start of the session: mixing them would make the numbers
    incomparable. Completed and out-of-memory launches are final; failed,
    timed-out and audit-failed ones are kept for review unless
    --retry_failed is given. Each resume is logged in resumes.jsonl.
    """
    manifest = json.loads((session / "manifest.json").read_text("utf-8"))
    if manifest["plan"] != plan:
        raise SystemExit(
            "ERROR: the plan (policies, launches, seed) differs from the "
            f"one stored in {session}/manifest.json; cannot resume."
        )
    old_defaults = {"scale": "1deg", "non_deterministic": False}
    for key in (
        "width",
        "steps",
        "measured",
        "extra_args",
        "seed",
        "scale",
        "non_deterministic",
    ):
        if manifest["args"].get(key, old_defaults.get(key)) != getattr(
            args, key
        ):
            raise SystemExit(
                f"ERROR: --{key} differs from the stored session "
                f"({manifest['args'].get(key)!r} vs {getattr(args, key)!r})"
            )
    now = provenance(Path(args.source), reference_path)
    for key in ("git_sha", "project_git_sha"):
        before = (manifest["provenance"].get(key) or {}).get("stdout")
        after = (now.get(key) or {}).get("stdout")
        if before != after:
            raise SystemExit(
                f"ERROR: {key} changed since the session started "
                f"({before!r} -> {after!r}); start a new session."
            )
    with (session / "resumes.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(now, default=str) + "\n")
    finished = {}
    launches = session / "launches.csv"
    for row in read_csv(launches) if launches.exists() else []:
        record = typed_record(row)
        final = record["status"] in FINAL_STATUSES or (not args.retry_failed)
        if not final:
            continue
        if record["status"] == "completed":
            record["_losses"] = launch_losses(session / record["run"])
        finished[record["run"]] = record
    return finished


# -------------------------------------------------------------------- main


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--workdir",
        help="directory to run training in; "
        "it must contain the data paths used by the config "
        "(for example sample_data/)",
    )
    parser.add_argument("--output_dir", default="ckpt_policy_runs")
    parser.add_argument(
        "--session_dir",
        metavar="DIR",
        help="use exactly this session folder instead of a time-stamped one."
        " If it already holds a session, the run RESUMES it: finished "
        "launches (completed or out of memory) are kept and never repeated, "
        "an interrupted launch is set aside, and the plan, workload and code "
        "must be unchanged",
    )
    parser.add_argument(
        "--retry_failed",
        action="store_true",
        help="when resuming, run launches that failed, timed out or failed "
        "the audit again (the old attempt stays in <run>.attempt-N). Off by "
        "default so that a bad launch is looked at, not silently replaced",
    )
    parser.add_argument(
        "--source",
        default=str(Path(__file__).resolve().parents[1]),
        help="checkout that provides neural_lam (default: "
        "the checkout containing this script)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="hidden_dim D; grid/mesh D/2, edge D/4 (default: 1024 for "
        "--scale 1deg, 256 for --scale 0p25)",
    )
    parser.add_argument(
        "--scale",
        choices=SCALES,
        default="1deg",
        help="data of the study: 1deg = reference workload (sample_data/ in "
        "--workdir); 0p25 = the 0.25 degree data (see --data_dir); the "
        "reference check is skipped for it",
    )
    parser.add_argument(
        "--data_dir",
        default=None,
        help="folder with configs/analysis_ocean.yaml and the 0.25 degree "
        f"graph, for --scale 0p25 (default: {DEFAULT_DATA_0P25})",
    )
    parser.add_argument(
        "--non_deterministic",
        action="store_true",
        help="pass --non_deterministic to train_model (deterministic "
        "algorithms are otherwise forced and about 4x slower). Results are "
        "then not comparable with the deterministic reference runs",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=2,
        help="training rollout length (--ar_steps_train)",
    )
    parser.add_argument(
        "--launches", type=int, default=6, help="fresh processes per policy"
    )
    parser.add_argument(
        "--measured",
        type=int,
        default=20,
        help=f"measured updates per launch (after {WARMUP} warmup)",
    )
    parser.add_argument(
        "--policies",
        nargs="+",
        type=variant_type,
        default=list(POLICIES),
        metavar="VARIANT",
        help="policies to compare; each may carry extras: unroll@k3 "
        "(checkpoint the first 3 steps only; also latent@k3), off+compile "
        "(--compile_layers). Plain policies: " + ", ".join(RUN_POLICIES),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261115,
        help="seed for run order and the bootstrap",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=900,
        help="seconds per launch, including start-up",
    )
    parser.add_argument(
        "--keep_logs",
        action="store_true",
        help="keep train.log of launches that passed their checks (default: "
        "delete it; logs of failed, out-of-memory and audit-failed launches "
        "are always kept)",
    )
    parser.add_argument(
        "--min_free_gib",
        type=float,
        default=30.0,
        help="stop before a launch if the disk of --workdir or the session "
        "folder has less free space than this (0 switches the check off)",
    )
    parser.add_argument("--train_module", default="neural_lam.train_model")
    parser.add_argument(
        "--extra_args",
        default="",
        help="further train_model arguments, as one string",
    )
    parser.add_argument(
        "--reference",
        metavar="PATH",
        help="experiments/reference_workload.py of the project repository "
        "(njord-dphpc); found automatically in ~/njord-dphpc if omitted",
    )
    parser.add_argument(
        "--skip_reference_check",
        action="store_true",
        help="do not compare with the reference workload (results are then "
        "NOT comparable with the shared baseline)",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="print the plan, commands and reference check, run nothing",
    )
    parser.add_argument(
        "--summarize_only",
        metavar="SESSION_DIR",
        help="recompute the summary of a finished session",
    )
    args = parser.parse_args(argv)
    if args.width is None:
        args.width = DEFAULT_WIDTH[args.scale]
    return args


def summarize_only(args):
    session = Path(args.summarize_only)
    records = read_csv(session / "launches.csv")
    policies = list(dict.fromkeys(r["policy"] for r in records))
    planned = len({r["repeat"] for r in records})
    rows, problems = write_results(session, records, args, policies, planned)
    print(markdown_table(rows))
    for problem in problems:
        print("SESSION PROBLEM:", problem)


def main(argv=None):
    args = parse_args(argv)
    if args.summarize_only:
        return summarize_only(args)
    args.extra_args = " ".join(
        part
        for part in (
            setting_flags(
                args.scale, args.data_dir, args.non_deterministic, args.width
            ),
            args.extra_args,
        )
        if part
    )
    if args.scale != "1deg" and not args.skip_reference_check:
        print(
            "Note: the shared reference workload is the 1 degree one; the "
            "reference check is skipped for --scale",
            args.scale,
            "\n",
        )
        args.skip_reference_check = True
    if not args.workdir and not args.dry_run:
        raise SystemExit("--workdir is required")
    reference_path, reference_report, same_workload = None, None, None
    if not args.skip_reference_check:
        reference_path = find_reference(args.reference, args.source)
        if reference_path is None:
            message = (
                f"{REFERENCE_NAME} (project repository njord-dphpc) not found."
                " Pull the project's main branch into ~/njord-dphpc, pass"
                " --reference PATH, or --skip_reference_check"
            )
            if not args.dry_run:
                raise SystemExit("ERROR: " + message)
            print("WARNING:", message, "\n")
        else:
            same_workload, reference_report = check_reference(
                load_reference(reference_path), args, args.policies[0]
            )
            print(f"Reference workload check ({reference_path}):")
            print(reference_report, "\n", flush=True)
            if same_workload is False:
                raise SystemExit(
                    "Stopping: not the shared reference workload, so the"
                    " numbers would not be comparable. Fix the flags (see"
                    " above) or pass --skip_reference_check."
                )
    for flag in (
        "--ckpt_unroll_steps",
        "--compile_layers",
        "--no-compile_layers",
    ):
        if flag in args.extra_args:
            raise SystemExit(
                f"ERROR: do not pass {flag} through --extra_args; use a "
                "variant label (unroll@k3, off+compile) so the audit knows "
                "what to expect."
            )
    for label in args.policies:
        variant = parse_variant(label)
        if variant["base"] in REMOVED_POLICIES:
            raise SystemExit(
                f"ERROR: {label}: the policy {variant['base']} was removed "
                "from train_model. To repeat a finished study that contains "
                "it, use the branch global-model."
            )
        if variant["k"] is not None and variant["k"] >= args.steps:
            raise SystemExit(
                f"ERROR: {label} needs fewer checkpointed steps than the "
                f"rollout length ({args.steps}); use plain 'unroll'."
            )
    if len(set(args.policies)) != len(args.policies):
        raise SystemExit("ERROR: --policies lists a variant twice")
    plan = build_plan(args.policies, args.launches, args.seed)
    if args.dry_run:
        for item in plan:
            command = [sys.executable, "-m", args.train_module] + training_args(
                args.width,
                args.steps,
                item["policy"],
                args.measured,
                args.extra_args,
            )
            print(item["run"], shlex.join(command), sep="\n  ")
        return None

    if args.session_dir:
        session = Path(args.session_dir).expanduser().resolve()
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        session = (
            Path(args.output_dir).expanduser().resolve()
            / f"ckpt_policy_{stamp}"
        )
    finished = {}
    if (session / "manifest.json").exists():
        finished = resume_session(session, plan, args, reference_path)
        print(
            f"Resuming {session}: {len(finished)} of {len(plan)} launches "
            "are already finished and will not be repeated",
            flush=True,
        )
    else:
        if session.exists() and any(session.iterdir()):
            raise SystemExit(
                f"ERROR: {session} exists and is not a benchmark session"
            )
        session.mkdir(parents=True, exist_ok=True)
        (session / "manifest.json").write_text(
            json.dumps(
                {
                    "args": vars(args),
                    "plan": plan,
                    "reference_check": {
                        "same_workload": same_workload,
                        "report": reference_report,
                    },
                    "provenance": provenance(Path(args.source), reference_path),
                },
                indent=2,
                default=str,
            )
            + "\n",
            encoding="utf-8",
        )
        if reference_report:
            (session / "reference_check.txt").write_text(
                reference_report + "\n", encoding="utf-8"
            )
    print("Session folder:", session, flush=True)

    records = []
    for index, item in enumerate(plan, 1):
        if item["run"] in finished:
            records.append(finished[item["run"]])
            continue
        problem = disk_problem([args.workdir, session], args.min_free_gib)
        if problem:
            print("DISK: " + problem, flush=True)
            write_results(session, records, args, args.policies, args.launches)
            return 3
        print(f"[{index}/{len(plan)}] {item['run']} ...", flush=True)
        set_aside_old_attempts(session, item["run"])
        record = run_launch(item, args, session)
        records.append(record)
        add_loss_comparison(records)
        write_results(session, records, args, args.policies, args.launches)
        print(
            f"    {record['status']}  mean_ms={record['mean_ms']}  "
            f"peak_alloc_mib={record['peak_allocated_mib']}",
            flush=True,
        )
        if record["audit_problems"]:
            print("    AUDIT:", record["audit_problems"], flush=True)
    add_loss_comparison(records)

    rows, problems = write_results(
        session, records, args, args.policies, args.launches
    )
    print()
    print(markdown_table(rows))
    for problem in problems:
        print("SESSION PROBLEM:", problem)
    # "oom" is a result ("does not fit"), the other failures are not
    bad = [
        r["run"]
        for r in records
        if r["status"] in ("failed", "timeout", "audit_failed")
    ]
    if bad:
        print("LAUNCHES TO CHECK (failed, timeout or audit_failed):", *bad)
    print("Results folder to share:", session)
    return 1 if bad or problems else 0


if __name__ == "__main__":
    sys.exit(main())
