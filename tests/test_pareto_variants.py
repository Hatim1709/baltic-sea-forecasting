"""
Tests for the variant labels (partial unroll, compile), the resumable session
and the Pareto-study tools. No GPU and no data needed: sessions are driven by
a fake training program that writes what StepMeasurements writes.
"""

# Standard library
import csv
import importlib.util
import os
import sys
import textwrap
from pathlib import Path

# Third-party
import pytest

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, BENCH / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


bench = load("ckpt_bench_variants", "run_ckpt_policy_benchmark.py")

PER_STEP = 8  # layer executions per forecast step in the fake program


# ------------------------------------------------------------ variant labels


@pytest.mark.parametrize(
    "label, expected",
    [
        ("off", ("off", None, False)),
        ("unroll@k3", ("unroll", 3, False)),
        ("off+compile", ("off", None, True)),
        ("unroll@k2+compile", ("unroll", 2, True)),
        ("unroll+internal+compile", ("unroll+internal", None, True)),
        ("latent", ("latent", None, False)),
        ("latent@k2", ("latent", 2, False)),
        ("latent+internal+compile", ("latent+internal", None, True)),
    ],
)
def test_parse_variant(label, expected):
    variant = bench.parse_variant(label)
    assert (variant["base"], variant["k"], variant["compile"]) == expected


@pytest.mark.parametrize(
    "label",
    ["unroll@k0", "unroll@k", "internal@k2", "bogus", "unroll@k2x", "+compile"],
)
def test_parse_variant_rejects_nonsense(label):
    with pytest.raises(ValueError):
        bench.parse_variant(label)


def test_training_args_carry_variant_flags():
    args = bench.training_args(1024, 6, "unroll@k3+compile", 20)
    assert args[args.index("--ckpt_policy") + 1] == "unroll"
    assert args[args.index("--ckpt_unroll_steps") + 1] == "3"
    assert "--compile_layers" in args
    plain = bench.training_args(1024, 6, "off", 20)
    assert "--ckpt_unroll_steps" not in plain
    assert "--compile_layers" not in plain


def test_run_names_are_file_system_safe():
    plan = bench.build_plan(["unroll@k3+compile", "off"], 1, seed=0)
    assert all(
        set(p["run"]) <= set("abcdefghijklmnopqrstuvwxyz0123456789-_")
        for p in plan
    )


# ------------------------------------------------------------------ the audit


def rows_for(policy, steps, counts, measured=3):
    rows = []
    base = bench.parse_variant(policy)["base"]
    for i in range(1, bench.WARMUP + measured + 1):
        rows.append(
            {
                "step": str(i),
                "phase": "warmup" if i <= bench.WARMUP else "measured",
                "step_ms": "10",
                "allocated_mib": "1",
                "reserved_mib": "1",
                "checkpointing": str(base.startswith(("unroll", "latent"))),
                "ckpt_policy": base,
                "internal_ckpt": {
                    "latent+internal": "True",
                    "latent+selective": "selective",
                }.get(base, "False"),
                **{k: str(v) for k, v in counts.items()},
            }
        )
    return rows


@pytest.mark.parametrize("steps, k", [(6, 1), (6, 3), (6, 5), (4, 2)])
def test_partial_unroll_audit_accepts_exact_counters(steps, k):
    n = PER_STEP * steps
    counts = {
        "layer_calls": n + k * PER_STEP,
        "layer_blocks": 0,
        "unroll_blocks": k,
    }
    label = f"unroll@k{k}"
    _, got, problems = bench.audit_launch(
        rows_for(label, steps, counts), {"policy": label}, 1024, steps, 3
    )
    assert problems == []
    assert bench.infer_layer_executions(label, got, steps)[0] == n


def test_partial_unroll_audit_detects_wrong_number_of_checkpointed_steps():
    steps, n = 6, PER_STEP * 6
    # Requested k=3 but every step was checkpointed
    counts = {"layer_calls": 2 * n, "layer_blocks": 0, "unroll_blocks": 6}
    _, _, problems = bench.audit_launch(
        rows_for("unroll@k3", steps, counts), {"policy": "unroll@k3"}, 1, steps, 3
    )
    assert problems
    # Requested k=3 but nothing was recomputed
    counts = {"layer_calls": n, "layer_blocks": 0, "unroll_blocks": 0}
    _, _, problems = bench.audit_launch(
        rows_for("unroll@k3", steps, counts), {"policy": "unroll@k3"}, 1, steps, 3
    )
    assert problems


def test_k_must_be_smaller_than_the_rollout():
    n, problems = bench.infer_layer_executions(
        "unroll@k6",
        {"layer_calls": 96, "layer_blocks": 0, "unroll_blocks": 6},
        6,
    )
    assert n is None and problems


def test_compile_log_check(tmp_path):
    log = tmp_path / "train.log"
    log.write_text("start\ntorch.compile: 21 GNN layers compiled\n")
    assert bench.compile_log_problem(log, True) is None
    assert bench.compile_log_problem(log, False)
    log.write_text("start\n")
    assert bench.compile_log_problem(log, True)
    assert bench.compile_log_problem(log, False) is None
    log.write_text("torch.compile: 0 GNN layers compiled\n")
    assert bench.compile_log_problem(log, True)


# ------------------------------------------------- sessions with a fake program

FAKE_TRAIN = textwrap.dedent(
    '''
    """Stand-in for neural_lam.train_model (writes the measurement CSV)"""
    import csv, sys, time

    def arg(name, default=None):
        if name in sys.argv:
            return sys.argv[sys.argv.index(name) + 1]
        return default

    mode = open("mode.txt").read()
    open("invocations.log", "a").write(" ".join(sys.argv[1:]) + "\\n")
    base = arg("--ckpt_policy")
    steps = int(arg("--ar_steps_train"))
    k = int(arg("--ckpt_unroll_steps", "-1"))
    compiled = "--compile_layers" in sys.argv
    total = int(arg("--limit_train_batches"))
    if "FAIL_PLAIN" in mode and base == "internal":
        sys.stderr.write("some unrelated crash\\n")
        sys.exit(1)
    per = 8
    n = per * steps
    k_eff = steps if k < 0 else k
    if base == "off":
        calls, blocks, unroll = n, 0, 0
    elif base == "unroll":
        calls, blocks, unroll = n + k_eff * per, 0, k_eff
    else:  # internal
        calls, blocks, unroll = 2 * n, n, 0
    if compiled and "NO_COMPILE_LINE" not in mode:
        print("torch.compile: 5 GNN layers compiled", flush=True)
    ms = 100.0 * calls / n * (0.9 if compiled else 1.0)
    with open(f"step-measurements-{time.time_ns()}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step","phase","epoch","step_ms","allocated_mib",
                    "reserved_mib","checkpointing","ckpt_policy",
                    "internal_ckpt","layer_calls","layer_blocks",
                    "unroll_blocks","loss"])
        for i in range(1, total + 1):
            w.writerow([i, "warmup" if i <= 5 else "measured", 0, ms,
                        1000 + 100 * (steps - unroll), 1500, base == "unroll",
                        base, base == "internal", calls, blocks, unroll, 1.0])
    '''
)

POLICIES = ["off", "unroll", "unroll@k2", "off+compile"]


def session_args(tmp_path, *extra, launches=2, policies=POLICIES, seed=None):
    source = tmp_path / "src"
    source.mkdir(exist_ok=True)
    (source / "fake_train.py").write_text(FAKE_TRAIN)
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    if not (work / "mode.txt").exists():
        (work / "mode.txt").write_text("ok")
    args = [
        "--workdir", str(work),
        "--output_dir", str(tmp_path / "out"),
        "--session_dir", str(tmp_path / "session"),
        "--source", str(source),
        "--train_module", "fake_train",
        "--steps", "4",
        "--launches", str(launches),
        "--measured", "4",
        "--timeout", "60",
        "--skip_reference_check",
        "--policies", *policies,
    ]
    if seed is not None:
        args += ["--seed", str(seed)]
    return args + list(extra), work, tmp_path / "session"


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_session_with_partial_unroll_and_compile(tmp_path):
    args, work, session = session_args(tmp_path)
    assert bench.main(args) == 0
    launches = read(session / "launches.csv")
    assert len(launches) == 8
    assert {r["status"] for r in launches} == {"completed"}
    assert {r["layer_executions_plain_forward"] for r in launches} == {"32"}
    summary = {r["policy"]: r for r in read(session / "summary.csv")}
    assert set(summary) == set(POLICIES)
    # fake program: unroll@k2 of 4 steps costs 1.5x, full unroll 2x
    assert float(summary["unroll@k2"]["time_ratio_vs_off"]) == pytest.approx(1.5)
    assert float(summary["unroll"]["time_ratio_vs_off"]) == pytest.approx(2.0)
    assert float(summary["off+compile"]["time_ratio_vs_off"]) == pytest.approx(0.9)


def test_missing_compile_line_fails_the_audit(tmp_path):
    args, work, session = session_args(tmp_path, launches=1)
    (work / "mode.txt").write_text("NO_COMPILE_LINE")
    assert bench.main(args) == 1
    status = {r["policy"]: r["status"] for r in read(session / "launches.csv")}
    assert status["off+compile"] == "audit_failed"
    assert status["off"] == "completed"


def test_resume_repeats_only_unfinished_launches(tmp_path):
    args, work, session = session_args(tmp_path)
    bench.main(args)
    first = (work / "invocations.log").read_text().splitlines()
    assert len(first) == 8
    # Simulate a kill: the last two launches are in the folder but were never
    # recorded in launches.csv
    rows = read(session / "launches.csv")
    killed = [r["run"] for r in rows[-2:]]
    with open(session / "launches.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows[:-2])
    assert bench.main(args) == 0
    second = (work / "invocations.log").read_text().splitlines()
    assert len(second) == 10  # exactly two more launches
    assert len(read(session / "launches.csv")) == 8
    for run in killed:  # the interrupted attempt is kept as evidence
        assert (session / f"{run}.attempt-1").is_dir()
        assert (session / run).is_dir()
    assert len((session / "resumes.jsonl").read_text().splitlines()) == 1


def test_resume_refuses_a_changed_plan(tmp_path):
    args, _, _ = session_args(tmp_path)
    bench.main(args)
    changed, _, _ = session_args(tmp_path, launches=3)
    with pytest.raises(SystemExit):
        bench.main(changed)
    changed, _, _ = session_args(tmp_path, seed=7)
    with pytest.raises(SystemExit):
        bench.main(changed)


def test_failed_launches_are_kept_until_retry_is_requested(tmp_path):
    policies = ["off", "internal"]
    args, work, session = session_args(
        tmp_path, launches=1, policies=policies
    )
    (work / "mode.txt").write_text("FAIL_PLAIN")
    assert bench.main(args) == 1
    status = {r["policy"]: r["status"] for r in read(session / "launches.csv")}
    assert status["internal"] == "failed"
    count = len((work / "invocations.log").read_text().splitlines())
    (work / "mode.txt").write_text("ok")
    # Without --retry_failed the failure is kept for review, not re-run
    assert bench.main(args) == 1
    assert len((work / "invocations.log").read_text().splitlines()) == count
    # With it, the launch is repeated and the old attempt stays on disk
    assert bench.main(args + ["--retry_failed"]) == 0
    status = {r["policy"]: r["status"] for r in read(session / "launches.csv")}
    assert status["internal"] == "completed"
    assert len(list(session.glob("*internal*.attempt-1"))) == 1


def test_non_session_folder_is_not_overwritten(tmp_path):
    args, _, session = session_args(tmp_path)
    session.mkdir()
    (session / "precious.txt").write_text("keep")
    with pytest.raises(SystemExit):
        bench.main(args)
    assert (session / "precious.txt").exists()


def test_reference_check_ignores_study_flags(tmp_path):
    reference = os.environ.get(
        "NJORD_REFERENCE_WORKLOAD",
        str(
            Path.home() / "njord-dphpc" / "experiments" / "reference_workload.py"
        ),
    )
    if not Path(reference).is_file():
        pytest.skip("project reference_workload.py not available")
    module = bench.load_reference(reference)

    class Args:
        width, steps, measured, extra_args = 1024, 2, 20, ""

    for label in ("off", "unroll@k1+compile"):
        same, report = bench.check_reference(module, Args, label)
        assert same, report


# ------------------------------------------------------- latent cut policies


@pytest.mark.parametrize(
    "policy, calls_factor, block_factor",
    [("latent", 2, 0), ("latent+internal", 3, 2), ("latent+selective", 3, 2)],
)
def test_latent_audit_expects_two_step_blocks_per_step(
    policy, calls_factor, block_factor
):
    steps, n = 3, PER_STEP * 3
    counts = {
        "layer_calls": calls_factor * n,
        "layer_blocks": block_factor * n,
        "unroll_blocks": 2 * steps,
    }
    _, got, problems = bench.audit_launch(
        rows_for(policy, steps, counts), {"policy": policy}, 1024, steps, 3
    )
    assert problems == []
    assert bench.infer_layer_executions(policy, got, steps)[0] == n
    # One block per step is what plain unroll would show: not the latent cut
    wrong = dict(counts, unroll_blocks=steps)
    _, _, problems = bench.audit_launch(
        rows_for(policy, steps, wrong), {"policy": policy}, 1, steps, 3
    )
    assert problems


@pytest.mark.parametrize("steps, k", [(6, 1), (6, 3), (4, 2)])
def test_partial_latent_audit(steps, k):
    n = PER_STEP * steps
    counts = {
        "layer_calls": n + k * PER_STEP,
        "layer_blocks": 0,
        "unroll_blocks": 2 * k,
    }
    label = f"latent@k{k}"
    _, got, problems = bench.audit_launch(
        rows_for(label, steps, counts), {"policy": label}, 1024, steps, 3
    )
    assert problems == []
    assert bench.infer_layer_executions(label, got, steps)[0] == n


def test_training_args_carry_latent_policy():
    args = bench.training_args(1024, 6, "latent@k2", 20)
    assert "--no-compile_layers" in args  # compiled layers are the default
    assert args[args.index("--deterministic") + 1] == "on"
    assert args[args.index("--ckpt_policy") + 1] == "latent"
    assert args[args.index("--ckpt_unroll_steps") + 1] == "2"


def test_removed_policies_are_read_but_not_run():
    for policy in bench.REMOVED_POLICIES:
        assert bench.parse_variant(policy)["base"] == policy
        with pytest.raises(SystemExit, match="was removed"):
            bench.main(
                ["--dry_run", "--skip_reference_check", "--policies", policy]
            )


def test_determinism_is_passed_explicitly():
    args = bench.training_args(1024, 2, "off", 20, "--non_deterministic")
    assert "--deterministic" not in args and "--non_deterministic" in args


# ------------------------------------------------------ disk space (12-21)


def test_launches_write_no_checkpoint_files():
    # Every launch used to leave about 1.7 GB of weights and optimizer state
    # in saved_models/ and filled the disk of the cluster.
    for policy in ("off", "unroll@k2+compile", "latent+internal"):
        assert "--no_checkpoints" in bench.training_args(1024, 6, policy, 20)


def test_disk_guard(tmp_path):
    assert bench.disk_problem([tmp_path], 0) is None
    message = bench.disk_problem([tmp_path], 10**9)
    assert "GiB free" in message and "resubmit" in message


def test_only_what_the_plots_need_is_kept(tmp_path):
    args, work, session = session_args(tmp_path, launches=1)
    (work / "mode.txt").write_text("NO_COMPILE_LINE")
    bench.main(args)
    status = {r["run"]: r["status"] for r in read(session / "launches.csv")}
    assert set(status.values()) == {"completed", "audit_failed"}
    for run, state in status.items():
        folder = session / run
        assert not (folder / "scratch").exists()
        assert list(folder.glob("step-measurements-*.csv"))
        assert (folder / "command.txt").exists()
        if state == "completed":  # checks passed: the log is deleted
            assert not (folder / "train.log").exists()
            assert (folder / "log_removed.txt").exists()
        else:  # a failed check keeps the log for review
            assert (folder / "train.log").exists()


def test_keep_logs_keeps_every_log(tmp_path):
    args, _, session = session_args(tmp_path, "--keep_logs", launches=1)
    assert bench.main(args) == 0
    assert all(
        (session / r["run"] / "train.log").exists()
        for r in read(session / "launches.csv")
    )
