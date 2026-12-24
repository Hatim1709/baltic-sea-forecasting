"""
Record the memory-per-operation trace (--trace_op_memory) for several
checkpoint policies, several launches each, for benchmarks/op_memory_plot.py.

Separate from the Pareto study: it has its own folders and does not use its
design, collector or runner (it only borrows the training command line of
run_ckpt_policy_benchmark.training_args, as profile_peak.py does). GPU only.

  python benchmarks/op_memory_run.py --workdir $DATA --output_dir $OUT \
      --width 512 --steps 2 --launches 5

Layout:  OUT/<policy>_r<launch>/op_memory.json and train.log. A launch whose
op_memory.json exists is skipped, so a repeated call resumes. Each launch is
a fresh process with its own seed (the operation sequence does not depend on
the seed; the repeats show that the curve is reproducible).

Choose the rollout length so that `off` fits: width 512 on a 16 GiB card
allows T=2 (13 GiB), not T=3. Policy labels are those of the benchmark runner
(off, unroll, internal, unroll+internal, latent, unroll@k1, ...).
"""

# Standard library
import argparse
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Third-party
import run_ckpt_policy_benchmark as bench  # noqa: E402

DEFAULT_POLICIES = ["off", "unroll", "internal", "unroll+internal", "latent"]
BASE_SEED = 20261219
TRACE_BATCH = 3  # updates 0-2 warm up (optimizer state, cuDNN, allocator)


def folder_name(policy, launch):
    """Folder of one launch, safe in a file name ('+' and '@' are spelled)"""
    label = policy.replace("+", "-").replace("@", "-")
    return f"{label}_r{launch}"


def launch_command(width, steps, policy, trace_dir, launch, extra=""):
    """Training command of one traced launch"""
    args = bench.training_args(width, steps, policy, 5, extra)
    args += ["--seed", str(BASE_SEED + launch)]
    args += ["--trace_op_memory", str(trace_dir)]
    args += ["--trace_batch", str(TRACE_BATCH)]
    return [sys.executable, "-m", "neural_lam.train_model"] + args


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--workdir", default=".", help="folder with sample_data/"
    )
    parser.add_argument("--output_dir", default="op_memory_runs")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--launches", type=int, default=5)
    parser.add_argument("--policies", nargs="+", default=DEFAULT_POLICIES)
    parser.add_argument("--extra_args", default="")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args(argv)

    out = Path(args.output_dir).expanduser().resolve()
    failed = []
    for policy in args.policies:
        bench.parse_variant(policy)  # fails early on a bad label
        for launch in range(1, args.launches + 1):
            trace_dir = out / folder_name(policy, launch)
            command = launch_command(
                args.width,
                args.steps,
                policy,
                trace_dir,
                launch,
                args.extra_args,
            )
            print(f"== {policy}, launch {launch}")
            print(shlex.join(command))
            if args.dry_run or (trace_dir / "op_memory.json").exists():
                continue
            trace_dir.mkdir(parents=True, exist_ok=True)
            with open(trace_dir / "train.log", "w", encoding="utf-8") as file:
                try:
                    code = subprocess.call(
                        command,
                        cwd=args.workdir,
                        stdout=file,
                        stderr=subprocess.STDOUT,
                        timeout=args.timeout,
                    )
                except subprocess.TimeoutExpired:
                    code = "timeout"
            if code != 0 or not (trace_dir / "op_memory.json").exists():
                print(f"   FAILED ({code}), see {trace_dir}/train.log")
                failed.append(f"{policy} r{launch}")
    if failed:
        print("\nFailed launches:", ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
