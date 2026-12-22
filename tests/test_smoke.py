"""Smoke test tooling: verdict, preflight disk checks, report of the study"""

# Standard library
import csv
import sys
from pathlib import Path

# Third-party
import pytest

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pareto_collect as collect  # noqa: E402
import pareto_design as design  # noqa: E402
import preflight  # noqa: E402
import smoke_verdict as smoke  # noqa: E402


def write_session(root, stage, rows):
    folder = Path(root) / stage
    folder.mkdir(parents=True)
    fields = [
        "run",
        "policy",
        "status",
        "audit_problems",
        "mean_ms",
        "peak_allocated_mib",
        "process_seconds",
        "max_rel_loss_diff_vs_off",
    ]
    with (folder / "launches.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)


def all_pass_rows(study, stage, **override):
    rows = []
    for index, variant in enumerate(design.stages_of(study)[stage]["variants"]):
        row = {
            "run": f"{index:02d}_{variant}_r1",
            "policy": variant,
            "status": "completed",
            "mean_ms": "500",
            "peak_allocated_mib": "9000",
            "process_seconds": "100",
        }
        row.update(override.get(variant, {}))
        rows.append(row)
    return rows


def full_study(tmp_path, study="nondet", **override):
    for stage in design.stages_of(study):
        write_session(tmp_path, stage, all_pass_rows(study, stage, **override))
    return tmp_path


def test_all_variants_pass(tmp_path, capsys):
    root = full_study(tmp_path)
    assert smoke.main(["--study", "nondet", "--root", str(root)]) == 0
    text = capsys.readouterr().out
    assert "SMOKE TEST PASS" in text and "Estimated GPU time" in text


@pytest.mark.parametrize(
    "bad",
    [
        {"status": "failed"},
        {"status": "audit_failed", "audit_problems": "wrong block count"},
        {"status": "timeout"},
        {"max_rel_loss_diff_vs_off": "0.5"},
    ],
)
def test_one_bad_variant_fails_the_smoke_test(tmp_path, bad, capsys):
    root = full_study(tmp_path, **{"latent+compile": bad})
    assert smoke.main(["--study", "nondet", "--root", str(root)]) == 1
    out = capsys.readouterr().out
    assert "SMOKE TEST FAIL" in out
    assert any(
        line.startswith("FAIL") and "latent+compile" in line
        for line in out.splitlines()
    )


def test_missing_variant_and_oom_and_warn(tmp_path, capsys):
    root = full_study(
        tmp_path,
        study="q025",
        off={"status": "oom"},
        latent={"max_rel_loss_diff_vs_off": "0.05"},
    )
    # an out-of-memory variant is a result, a small loss difference a warning
    assert smoke.main(["--study", "q025", "--root", str(root)]) == 0
    assert smoke.main(["--study", "q025", "--root", str(root), "--no_oom"]) == 1
    out = capsys.readouterr().out
    assert "OOM" in out and "WARN" in out
    # a stage with no session at all fails
    other = tmp_path / "other"
    assert smoke.main(["--study", "q025", "--root", str(other)]) == 1


def test_time_estimate_uses_the_full_measurement():
    row = {"process_seconds": "100", "mean_ms": "1000"}
    # (100 s + 15 more updates of 1 s) x 8 launches
    assert smoke.estimate_hours(row, 8) == pytest.approx(8 * 115 / 3600)


def test_collect_report_uses_the_design_of_its_study(tmp_path):
    point = {"steps": 6, "variant": "latent+compile", "n_completed": 0,
             "n_oom": 0, "n_failed_other": 0, "fits": False}
    nondet = "\n".join(collect.completeness_report([], 8, "nondet"))
    first = "\n".join(collect.completeness_report([], 8))
    assert "T=6 latent+compile" in nondet
    assert "latent+compile" not in first and "T=6 unroll@k5" in first
    del point


def test_preflight_disk_checks(tmp_path):
    ok = preflight.check_disk(tmp_path, minimum_gib=0)
    assert ok[0][0] == preflight.OK
    full = preflight.check_disk(tmp_path, minimum_gib=10**9)
    assert full[0][0] == preflight.FAIL
    leftovers = tmp_path / "saved_models" / "run"
    leftovers.mkdir(parents=True)
    (leftovers / "last.ckpt").write_bytes(b"x" * 1024)
    assert all(
        status == preflight.OK
        for status, _ in preflight.check_disk(tmp_path, minimum_gib=0)
    )


def test_preflight_knows_the_no_checkpoints_flag():
    source = Path(__file__).resolve().parents[1]
    assert preflight.check_no_checkpoints(source)[0][0] == preflight.OK
