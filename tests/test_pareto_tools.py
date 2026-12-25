"""
Tests for the Pareto-study tools (benchmarks/pareto_design.py,
pareto_collect.py, forward_work.py, roofline_probe.py). The parts that need
torch and a GPU (the dispatch-mode counter, the microbenchmarks) are covered
by their own --selftest on the cluster; everything else is tested here with
synthetic and real pilot data.
"""

# Standard library
import csv
import importlib.util
import json
import sys
from pathlib import Path

# Third-party
import pytest

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCH))


def load(name):
    spec = importlib.util.spec_from_file_location(name, BENCH / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


design = load("pareto_design")
collect = load("pareto_collect")
work = load("forward_work")
probe = load("roofline_probe")
runner = load("run_ckpt_policy_benchmark")

PILOT = BENCH / "results" / "piora_2026-11-20"


# ------------------------------------------------------------------- design


def test_every_design_variant_is_valid_for_the_runner():
    for name, stage in design.STAGES.items():
        for variant in stage["variants"]:
            parsed = runner.parse_variant(variant)
            if parsed["k"] is not None:
                assert parsed["k"] < stage["steps"], (name, variant)
        assert len(set(stage["variants"])) == len(stage["variants"])


def test_design_covers_all_implemented_policies_at_the_main_rollout():
    main = design.STAGES["t6_main"]["variants"]
    # The latent cut policies are not part of the study design yet; they run
    # through the same runner with --policies latent latent+internal ...
    assert set(runner.ALL_POLICIES) - set(runner.LATENT_POLICIES) <= set(main)
    assert {f"unroll@k{k}" for k in range(1, 6)} <= set(main)
    compiled = [
        v for v in design.STAGES["t6_compile"]["variants"] if "compile" in v
    ]
    assert compiled and "off" in design.STAGES["t6_compile"]["variants"]


def test_design_hash_depends_on_launch_count():
    assert design.design(8)["sha256"] == design.design(8)["sha256"]
    assert design.design(8)["sha256"] != design.design(10)["sha256"]


def test_planned_launch_total():
    rows = design.planned_launches(8)
    assert sum(r[3] for r in rows) == 8 * sum(
        len(s["variants"]) for s in design.STAGES.values()
    )


def test_stage_seeds_are_distinct():
    seeds = [s["seed"] for s in design.STAGES.values()]
    assert len(set(seeds)) == len(seeds)


# ------------------------------------------------ follow-up studies (12-18)


def all_followup_stages():
    for study in ("nondet", "q025", "nondet_fixed", "q025_fixed"):
        for name, stage in design.stages_of(study).items():
            yield study, name, stage


def test_first_study_design_hash_is_unchanged():
    # Recorded in the finished study (pareto_design.json of the A100 run);
    # the follow-up studies must not change it.
    assert design.design(8)["sha256"] == (
        "be960543cae20a5d1d43b2254320ce50456bcb7a2a53f7b717d856f663707738"
    )


def test_followup_variants_are_valid_for_the_runner():
    for _, name, stage in all_followup_stages():
        for variant in stage["variants"]:
            parsed = runner.parse_variant(variant)
            if parsed["k"] is not None:
                assert parsed["k"] < stage["steps"], (name, variant)
        assert len(set(stage["variants"])) == len(stage["variants"])
        assert "off" in stage["variants"]  # the paired reference
        assert {"latent", "latent+internal"} <= set(stage["variants"])


# What torch.compile refuses (neural_lam.checkpointing.compile_conflict)
COMPILE_BLOCKED = {
    "selective",
    "unroll+internal",
    "unroll+selective",
    "latent+internal",
    "latent+selective",
}


def test_final_study_covers_every_policy_and_all_compile_options():
    for name, stage in design.stages_of("nondet").items():
        eager = [v for v in stage["variants"] if not v.endswith("+compile")]
        assert set(design.EAGER_POLICIES) <= set(eager), name
        compiled = [v for v in stage["variants"] if v.endswith("+compile")]
        assert compiled, name
        for variant in compiled:
            parsed = runner.parse_variant(variant)
            assert parsed["base"] not in COMPILE_BLOCKED, variant
            # every compiled variant has its eager twin in the same session
            assert variant[: -len("+compile")] in eager, variant
    t6 = design.stages_of("nondet")["t6_nd"]["variants"]
    assert {f"unroll@k{k}" for k in range(1, 6)} <= set(t6)
    for variant in design.stages_of("q025")["t1_q"]["variants"]:
        if variant.endswith("+compile"):
            assert runner.parse_variant(variant)["base"] not in COMPILE_BLOCKED


def test_repeated_studies_add_only_compiled_variants():
    for study in ("nondet", "q025"):
        old = design.stages_of(study).values()
        new = design.stages_of(f"{study}_fixed").values()
        for before, after in zip(old, new):
            assert after["steps"] == before["steps"]
            count = len(before["variants"])
            assert after["variants"][:count] == before["variants"]
            added = after["variants"][count:]
            for variant in added:
                assert variant.endswith("+compile")
                assert runner.parse_variant(variant)["base"] not in COMPILE_BLOCKED
                assert variant[: -len("+compile")] in after["variants"]


def test_first_run_design_hashes_are_unchanged():
    root = Path(__file__).parents[1] / "benchmarks/results"
    for study, launches in (("nondet", 8), ("q025", 3)):
        path = root / "piora_2026-12-21_final" / study / "pareto_design.json"
        recorded = json.loads(path.read_text("utf-8"))["sha256"]
        assert design.design(launches, study)["sha256"] == recorded


def test_stage_names_and_seeds_are_unique_over_all_studies():
    names, seeds = [], []
    for spec in design.STUDIES.values():
        names += list(spec["stages"])
        seeds += [stage["seed"] for stage in spec["stages"].values()]
    assert len(set(names)) == len(names)
    assert len(set(seeds)) == len(seeds)
    # the job script and the collector look at stage folders called t*
    assert all(name.startswith("t") for name in names)


def test_combined_studies_pool_the_study_and_its_addon():
    planned = collect.planned_by_point(8, "nondet_compiled")
    assert planned[(6, "off")] == 16  # in both sessions
    assert planned[(6, "unroll+compile")] == 8
    assert planned[(6, "latent+internal+compile")] == 8
    assert not set(design.COMBINED) & set(design.STUDIES)  # not runnable


def test_followup_design_records_its_settings():
    nondet = design.design(8, "nondet")
    q025 = design.design(3, "q025")
    assert nondet["runner_flags"] == "--non_deterministic"
    assert "--scale 0p25" in q025["runner_flags"] and q025["width"] == 256
    assert len({nondet["sha256"], q025["sha256"]}) == 2
    assert design.find_stage("t1_q")[0] == "q025"


def test_planned_launches_per_study():
    rows = design.planned_launches(3, study="q025")
    assert {r[0] for r in rows} == {"t1_q", "t2_q"}
    assert collect.planned_by_point(3, "q025")[(1, "latent")] == 3


def test_setting_flags():
    assert runner.setting_flags("1deg", None, False, 1024) == ""
    assert runner.setting_flags("1deg", None, True, 1024) == (
        "--non_deterministic"
    )
    flags = runner.setting_flags("0p25", "/data", True, 256).split()
    assert flags[flags.index("--config_path") + 1] == (
        "/data/configs/analysis_ocean.yaml"
    )
    assert flags[flags.index("--graph") + 1] == "global_cluster_analysis"
    assert flags[flags.index("--hidden_dim_edge") + 1] == "32"
    assert flags[flags.index("--latent_dim") + 1] == "256"
    assert "--non_deterministic" in flags


def test_runner_dry_run_for_the_025_scale(capsys):
    runner.main(
        [
            "--dry_run",
            "--scale",
            "0p25",
            "--non_deterministic",
            "--launches",
            "1",
            "--steps",
            "1",
            "--policies",
            "latent",
        ]
    )
    out = capsys.readouterr().out
    assert "reference check is skipped" in out
    command = out.strip().splitlines()[-1].split()
    # the later (0.25 degree) value wins in argparse: it comes last
    assert command[len(command) - 1 - command[::-1].index("--graph") + 1] == (
        "global_cluster_analysis"
    )
    assert "--non_deterministic" in command
    assert command[command.index("--hidden_dim") + 1] == "256"


def test_non_deterministic_flag_can_be_stripped_before_the_comparison():
    args = runner.training_args(
        1024, 2, "off", 20, runner.setting_flags("1deg", None, True, 1024)
    )
    assert "--non_deterministic" in args
    assert "--non_deterministic" not in runner.without_flag(
        args, "--non_deterministic"
    )


def test_compile_verdict_names_checkpoint_errors(tmp_path):
    verdict = load("compile_ckpt_verdict")
    session = tmp_path / "s"
    for run, status, log in (
        ("01_off_r1", "completed", "fine"),
        (
            "02_unroll-compile_r1",
            "audit_failed",
            "torch.utils.checkpoint."
            "CheckpointError: A different number of tensors was saved",
        ),
    ):
        (session / run).mkdir(parents=True)
        (session / run / "train.log").write_text(log)
    header = (
        "run,repeat,policy,width,forecast_steps,status,returncode,"
        "measured_steps,mean_ms,median_ms,stdev_ms,peak_allocated_mib,"
        "peak_reserved_mib,layer_calls,layer_blocks,unroll_blocks,"
        "layer_executions_plain_forward,max_rel_loss_diff_vs_off,"
        "audit_problems,process_seconds"
    )
    (session / "launches.csv").write_text(
        header + "\n"
        "01_off_r1,1,off,512,2,completed,0,5,1400,1400,0,13000,14000,42,0,0,"
        "42,0.0,,60\n"
        "02_unroll-compile_r1,1,unroll+compile,512,2,audit_failed,0,5,,,,,,,"
        ",,,,CheckpointError,60\n"
    )
    text, failures, support = verdict.report([session])
    assert failures == 1
    assert support == {"unroll": {"ok": 0, "broken": 1}}
    assert "REASON:" in text and "FIX:" in text
    assert "unroll               BROKEN" in text
    assert "PASS  T=2  off" in text and "FAIL  T=2  unroll+compile" in text
    assert "CheckpointError" in text and "VERDICT: FAIL" in text
    assert verdict.report([tmp_path / "missing"])[1] == 1
    assert verdict.main([str(session)]) == 1


# ------------------------------------------------------------- synthetic data

FIELDS = (
    "run,repeat,policy,width,forecast_steps,status,returncode,measured_steps,"
    "mean_ms,median_ms,stdev_ms,peak_allocated_mib,peak_reserved_mib,"
    "layer_calls,layer_blocks,unroll_blocks,layer_executions_plain_forward,"
    "max_rel_loss_diff_vs_off,audit_problems,process_seconds"
).split(",")


def write_launches(path, spec, steps=6, launches=6):
    """
    spec: {variant: (mean ms, peak MiB, status)}. Adds a small deterministic
    spread so intervals are not degenerate.
    """
    rows = []
    for repeat in range(1, launches + 1):
        for variant, (ms, mib, status) in spec.items():
            row = dict.fromkeys(FIELDS, "")
            wiggle = 1 + 0.004 * ((repeat * 7 + len(variant)) % 5 - 2)
            row.update(
                run=f"{len(rows) + 1:02d}_{variant}_r{repeat}",
                repeat=repeat,
                policy=variant,
                width=1024,
                forecast_steps=steps,
                status=status,
            )
            if status == "completed":
                row.update(
                    mean_ms=ms * wiggle,
                    peak_allocated_mib=mib + (repeat % 3),
                    peak_reserved_mib=mib * 1.1,
                )
            rows.append(row)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


SPEC = {
    "off": (1000.0, 8000.0, "completed"),
    "unroll": (1800.0, 2000.0, "completed"),
    "unroll@k3": (1400.0, 5000.0, "completed"),
    "internal": (1850.0, 3500.0, "completed"),  # slower AND larger than unroll
    "selective": (1900.0, 6000.0, "completed"),  # worse than k3 on both
    "unroll+internal": (2400.0, 1500.0, "completed"),
    "off+compile": (920.0, 7400.0, "completed"),
}


@pytest.fixture
def points(tmp_path):
    path = tmp_path / "launches.csv"
    spec = dict(SPEC, **{"unroll+selective": (2600.0, 4000.0, "oom")})
    write_launches(path, spec)
    rows = collect.read_launches(path, "stage_x")
    return collect.build_points(rows, 6), rows


def by_variant(points):
    return {p["variant"]: p for p in points}


def test_points_have_intervals_and_memory_spread(points):
    table, _ = points
    p = by_variant(table)["off"]
    assert p["n_completed"] == 6
    assert p["time_ms_ci_low"] < p["time_ms_mean"] < p["time_ms_ci_high"]
    assert (
        p["peak_alloc_mib_ci_low"]
        <= p["peak_alloc_mib_mean"]
        <= (p["peak_alloc_mib_ci_high"])
    )
    assert p["peak_alloc_mib_min"] <= p["peak_alloc_mib_max"]
    assert p["time_rel_half_width"] < 0.05 and p["precision_ok"]
    assert p["base_policy"] == "off" and not p["compile"]


def test_variant_fields_are_parsed(points):
    table, _ = points
    got = by_variant(table)
    assert got["unroll@k3"]["unroll_k"] == 3
    assert got["unroll@k3"]["base_policy"] == "unroll"
    assert (
        got["off+compile"]["compile"]
        and got["off+compile"]["base_policy"] == "off"
    )


def test_out_of_memory_variant_is_kept_as_a_result(points):
    table, _ = points
    p = by_variant(table)["unroll+selective"]
    assert p["fits"] is False and p["n_oom"] == 6 and p["n_completed"] == 0
    assert "time_ms_mean" not in p


def test_pareto_status_uses_intervals(points):
    table, _ = points
    got = by_variant(table)
    # eager frontier: off (fast), k3 (middle), unroll, unroll+internal (small)
    for name in ("off", "unroll@k3", "unroll", "unroll+internal"):
        assert got[name]["frontier_eager"] == "non_dominated", name
    # internal: slower than k3 and larger than unroll -> robustly dominated
    assert got["internal"]["frontier_eager"] == "dominated"
    assert "unroll" in got["internal"]["frontier_eager_by"]
    assert got["selective"]["frontier_eager"] == "dominated"
    # a compile variant is ignored by the eager classification ...
    assert got["off+compile"]["frontier_eager"] is None
    # ... but beats plain off when everything is considered
    assert got["off"]["frontier_all"] == "dominated"
    assert "off+compile" in got["off"]["frontier_all_by"]


def test_overlapping_intervals_are_not_called_dominated():
    a = {
        "variant": "a",
        "time_ms_mean": 100,
        "time_ms_ci_low": 95,
        "time_ms_ci_high": 105,
        "peak_alloc_mib_mean": 10,
        "peak_alloc_mib_ci_low": 9,
        "peak_alloc_mib_ci_high": 11,
    }
    b = dict(
        a,
        variant="b",
        time_ms_mean=102,
        time_ms_ci_low=97,
        time_ms_ci_high=107,
        peak_alloc_mib_mean=20,
        peak_alloc_mib_ci_low=19,
        peak_alloc_mib_ci_high=21,
    )
    assert collect.dominates(a, b, robust=False)
    assert not collect.dominates(a, b, robust=True)  # time intervals overlap


def test_ratios_are_paired_within_the_session(points):
    _, rows = points
    ratios = {r["variant"]: r for r in collect.build_ratios(rows)}
    assert ratios["unroll"]["time_ratio_vs_off"] == pytest.approx(1.8, rel=0.02)
    assert ratios["unroll"]["mem_ratio_vs_off"] == pytest.approx(0.25, rel=0.01)
    assert ratios["unroll"]["n_pairs"] == 6
    unroll = ratios["unroll"]
    assert unroll["time_ratio_ci_low"] <= unroll["time_ratio_vs_off"]
    assert "off" not in ratios


def test_completeness_report_flags_missing_short_and_failed(points):
    table, _ = points
    report = "\n".join(collect.completeness_report(table, 8))
    assert "SHORT    T=6 off" in report  # 6 of the planned 8+8
    assert "OOM      T=6 unroll+selective" in report
    assert "MISSING  T=6 unroll@k1" in report


def test_bootstrap_is_reproducible_and_needs_two_values():
    assert collect.bootstrap_ci([1.0], max, 1) == (None, None)
    v = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert collect.bootstrap_ci(v, max, 7, 500) == collect.bootstrap_ci(
        v, max, 7, 500
    )
    assert collect.point_seed("a", 1) == collect.point_seed("a", 1)
    assert collect.point_seed("a", 1) != collect.point_seed("a", 2)


def test_pooling_two_sessions_keeps_session_means(tmp_path):
    first, second = (
        tmp_path / "a" / "launches.csv",
        tmp_path / "b" / "launches.csv",
    )
    for path, ms in ((first, 1000.0), (second, 1010.0)):
        path.parent.mkdir()
        write_launches(path, {"off": (ms, 8000.0, "completed")})
    rows = collect.read_launches(first) + collect.read_launches(second)
    (point,) = collect.build_points(rows, 8)
    assert point["n_completed"] == 12
    assert point["stages"] == "a;b"
    means = point["session_means_ms"]
    assert means.startswith("a:") and ";b:" in means


# -------------------------------------------------------- real pilot (regression)


@pytest.mark.skipif(not PILOT.exists(), reason="pilot results not in checkout")
def test_pilot_data_reproduces_published_numbers():
    rows = collect.read_launches(PILOT / "launches_t2.csv")
    table = by_variant(collect.build_points(rows, 6))
    # first A100 study (POLICIES.md): off 1424 ms / 29692 MiB,
    # unroll about 1.81x, internal 1.79x
    assert table["off"]["time_ms_mean"] == pytest.approx(1424, rel=0.01)
    assert table["off"]["peak_alloc_mib_max"] == pytest.approx(29692, abs=2)
    ratios = {r["variant"]: r for r in collect.build_ratios(rows)}
    assert ratios["internal"]["time_ratio_vs_off"] == pytest.approx(
        1.79, abs=0.01
    )
    assert ratios["selective"]["time_ratio_vs_off"] == pytest.approx(
        1.76, abs=0.01
    )
    assert ratios["internal"]["mem_ratio_vs_off"] == pytest.approx(
        0.58, abs=0.005
    )


# ----------------------------------------------------------------- roofline


def probe_json(path, device, copy, matmul):
    kernels = {
        "copy_fp32": {
            "unit": "GB/s",
            "median_rate": copy,
            "best_rate": copy * 1.02,
        },
        "matmul_bf16": {
            "unit": "TFLOP/s",
            "median_rate": matmul,
            "best_rate": matmul * 1.01,
        },
    }
    path.write_text(json.dumps({"device": device, "kernels": kernels}))


def test_roofline_ceilings_pool_launches(tmp_path):
    paths = []
    for i, (copy, mm) in enumerate([(1500, 250), (1520, 252), (1510, 251)]):
        p = tmp_path / f"roofline_{i}.json"
        probe_json(p, "A100", copy, mm)
        paths.append(p)
    result = collect.roofline_ceilings(paths)
    row = result["kernels"]["copy_fp32"]
    assert row["n_launches"] == 3
    assert row["ceiling_median_of_launch_medians"] == 1510
    assert row["best_block_any_launch"] == pytest.approx(1520 * 1.02)
    assert row["ci_low"] <= 1510 <= row["ci_high"]
    assert result["devices"] == ["A100"]


def test_roofline_bounds_by_hand(tmp_path):
    ceilings = {
        "kernels": {
            "copy_fp32": {"ceiling_median_of_launch_medians": 1000.0},  # GB/s
            "matmul_bf16": {
                "ceiling_median_of_launch_medians": 200.0
            },  # TFLOP/s
        }
    }
    # forward: 4e12 FLOP and 2e11 bytes; measured 500 ms
    total = {
        "flops": 4e12,
        "bytes_model": 2e11,
        "bytes_naive": 3e11,
        "intensity_flop_per_byte_model": 20.0,
    }
    data = {
        "meta": {
            "policy": "off",
            "ar_steps_train": 1,
            "hidden_dim": 1024,
            "forward_ms_mean": 500.0,
        },
        "work": {"forward": {"total": total, "by_category": {}}},
    }
    path = tmp_path / "forward_work.json"
    path.write_text(json.dumps(data))
    (entry,) = collect.roofline_bounds(ceilings, [path])
    assert entry["compute_bound_ms"] == pytest.approx(20.0)  # 4e12 / 2e14 s
    bound = entry["bounds"]["copy_fp32"]
    assert bound["memory_bound_ms"] == pytest.approx(200.0)  # 2e11 / 1e12 s
    assert bound["lower_bound_ms"] == pytest.approx(200.0)  # memory dominates
    assert bound["fraction_of_bound"] == pytest.approx(0.4)
    assert bound["max_speedup_if_at_bound"] == pytest.approx(2.5)


def test_collect_main_writes_all_tables(tmp_path):
    root = tmp_path / "study"
    (root / "t6_main").mkdir(parents=True)
    write_launches(root / "t6_main" / "launches.csv", SPEC)
    (root / "roofline").mkdir()
    probe_json(root / "roofline" / "roofline_1.json", "A100", 1500, 250)
    probe_json(root / "roofline" / "roofline_2.json", "A100", 1510, 251)
    out = tmp_path / "collected"
    assert collect.main(["--root", str(root), "--output_dir", str(out)]) == 0
    for name in (
        "pareto_points.csv",
        "pareto_ratios.csv",
        "roofline_ceilings.json",
        "collect_report.txt",
    ):
        assert (out / name).exists(), name
    with open(out / "pareto_points.csv", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == len(SPEC)


def test_collect_twice_over_the_same_folder(tmp_path):
    """A second run must not read its own output (roofline_bounds.json
    matches the probe pattern roofline_*.json) when the output folder lies
    inside the study folder, as in the Piora study"""
    root = tmp_path / "study"
    (root / "t6_main").mkdir(parents=True)
    write_launches(root / "t6_main" / "launches.csv", SPEC)
    (root / "roofline").mkdir()
    probe_json(root / "roofline" / "roofline_1.json", "A100", 1500, 250)
    probe_json(root / "roofline" / "roofline_2.json", "A100", 1510, 251)
    out = root / "collected"
    args = ["--root", str(root), "--output_dir", str(out)]
    assert collect.main(args) == 0
    (out / "roofline_bounds.json").write_text("[]")  # a list, as written
    assert collect.main(args) == 0  # used to raise TypeError
    # Same when the output folder is elsewhere but the files were copied in
    (root / "roofline" / "roofline_bounds.json").write_text("[]")
    assert (
        collect.main(
            ["--root", str(root), "--output_dir", str(tmp_path / "other")]
        )
        == 0
    )


def test_failed_variant_is_not_reported_as_out_of_memory(tmp_path):
    spec = {
        "off": (1000.0, 8000.0, "completed"),
        "unroll+compile": (0.0, 0.0, "audit_failed"),
        "internal+compile": (0.0, 0.0, "oom"),
    }
    root = tmp_path / "study"
    (root / "t6_main").mkdir(parents=True)
    write_launches(root / "t6_main" / "launches.csv", spec)
    out = tmp_path / "collected"
    assert collect.main(["--root", str(root), "--output_dir", str(out)]) == 0
    lines = (out / "collect_report.txt").read_text().splitlines()
    crashed = next(
        l for l in lines if "unroll+compile" in l and "no result" in l
    )
    assert "out of memory" not in crashed
    assert any("internal+compile" in l and "out of memory" in l for l in lines)


# ------------------------------------------------- forward_work, pure parts


@pytest.mark.parametrize(
    "op, category",
    [
        ("aten.addmm.default", "matmul"),
        ("aten.mm.default", "matmul"),
        ("aten.bmm.default", "matmul"),
        ("aten.index.Tensor", "gather"),
        ("aten.index_select.default", "gather"),
        ("aten.index_add.default", "scatter"),
        ("aten.scatter_add_.default", "scatter"),
        ("aten.index_put_.default", "scatter"),
        ("aten._to_copy.default", "copy_cast"),
        ("aten.native_layer_norm.default", "norm"),
        ("aten.native_layer_norm_backward.default", "norm"),
        ("aten.cat.default", "cat"),
        ("aten.sum.dim_IntList", "reduction"),
        ("aten.silu.default", "elementwise"),
        ("aten.mul.Tensor", "elementwise"),
        ("aten._fused_adamw_.default", "elementwise"),
        ("aten.something_new.default", "other"),
        ("aten.ne.Tensor", "elementwise"),
        ("aten.eq_.Scalar", "elementwise"),
    ],
)
def test_categorize(op, category):
    assert work.categorize(op) == category


def test_matmul_flops():
    assert work.matmul_flops("mm", [(4, 8), (8, 2)]) == 2 * 4 * 8 * 2
    assert work.matmul_flops("addmm", [(2,), (4, 8), (8, 2)]) == 2 * 4 * 8 * 2
    assert work.matmul_flops("bmm", [(3, 4, 8), (3, 8, 2)]) == 2 * 3 * 4 * 8 * 2
    assert work.matmul_flops("add", [(4,), (4,)]) == 0


def test_phase_summary_and_report():
    forward, backward = work.fresh_tally(), work.fresh_tally()
    forward["matmul"].update(
        calls=2,
        flops=10**9,
        bytes_model=2**29,
        bytes_naive=2**30,
        elements_out=5,
    )
    forward["gather"].update(calls=1, bytes_model=2**28, bytes_naive=2**30)
    backward["matmul"].update(
        calls=4, flops=2 * 10**9, bytes_model=2**30, bytes_naive=2**30
    )
    summary = work.summarize_phases({"forward": forward, "backward": backward})
    total = summary["update"]["total"]
    assert total["flops"] == 3 * 10**9
    assert summary["forward"]["total"]["bytes_model"] == 2**29 + 2**28
    assert summary["forward"]["total"]["intensity_flop_per_byte_model"] == (
        pytest.approx(10**9 / (2**29 + 2**28))
    )
    text = work.report_text(
        {
            "meta": {
                "policy": "off",
                "ar_steps_train": 1,
                "hidden_dim": 1024,
                "device": "x",
                "torch": "y",
                "forward_ms_mean": 12.5,
            },
            "work": summary,
            "unclassified_ops": {"aten.foo.default": 3},
        }
    )
    assert (
        "[forward]" in text and "matmul" in text and "aten.foo.default" in text
    )


# ------------------------------------------------- roofline_probe, pure parts


def test_probe_sizes_shrink_with_scale():
    big, small = probe.plan_sizes(1.0), probe.plan_sizes(0.25)
    assert probe.buffer_bytes(small) < probe.buffer_bytes(big)
    assert probe.buffer_bytes(big) / 2**30 < 40  # fits an 80 GB GPU easily
    assert small["matmul_square"] % 64 == 0


def test_probe_summary_rates():
    cases = [
        {"name": "copy", "kind": "bandwidth", "amount": 2e9},
        {"name": "mm", "kind": "compute", "amount": 4e12},
    ]
    samples = {"copy": [1e-3, 2e-3], "mm": [0.02, 0.04]}
    out = probe.summarize(cases, samples)
    assert (
        out["copy"]["rates"] == [2000.0, 1000.0]
        and out["copy"]["unit"] == "GB/s"
    )
    assert out["copy"]["best_rate"] == 2000.0
    assert (
        out["mm"]["rates"] == [200.0, 100.0] and out["mm"]["unit"] == "TFLOP/s"
    )
    assert "copy" in probe.text_report(
        {"device": "d", "scale": 1, "blocks": 2, "iters": 1, "kernels": out}
    )
