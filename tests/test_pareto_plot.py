"""Tests of benchmarks/pareto_plot.py (no GPU, no torch; plot test needs
matplotlib)"""

# Standard library
import csv
import importlib.util
from pathlib import Path

# Third-party
import pytest

HERE = Path(__file__).resolve().parent.parent / "benchmarks"
spec = importlib.util.spec_from_file_location(
    "pareto_plot", HERE / "pareto_plot.py"
)
plot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot)

FIELDS = [
    "steps", "variant", "n_planned", "n_completed", "n_oom", "fits",
    "time_ms_mean", "time_ms_ci_low", "time_ms_ci_high",
    "peak_alloc_mib_mean", "peak_alloc_mib_ci_low", "peak_alloc_mib_ci_high",
    "frontier_all",
]  # fmt: skip


def point(variant, time_ms, mib, status, steps=6, fits=True, n=8, oom=0):
    row = {"steps": steps, "variant": variant, "n_planned": 8, "n_oom": oom}
    row.update(n_completed=n if fits else 0, fits=str(fits))
    if fits:
        row.update(
            time_ms_mean=time_ms,
            time_ms_ci_low=time_ms * 0.99,
            time_ms_ci_high=time_ms * 1.01,
            peak_alloc_mib_mean=mib,
            peak_alloc_mib_ci_low=mib - 1,
            peak_alloc_mib_ci_high=mib + 1,
            frontier_all=status,
        )
    return row


def write_points(path):
    rows = [
        point("off", 4000, 73000, "non_dominated"),
        point("unroll", 7500, 19000, "non_dominated"),
        point("internal", 7400, 32000, "non_dominated"),
        point("selective", 7600, 48000, "dominated_means_only"),
        point("unroll+selective", 11000, 30000, "dominated"),
        point("unroll@k1", 4500, 60000, "non_dominated"),
        point("unroll@k3", 5600, 41000, "non_dominated"),
        point("off+compile", 0, 0, None, fits=False, oom=8),
        point("unroll+compile", 0, 0, None, fits=False, oom=0),
        point("off", 1400, 29000, "non_dominated", steps=2),
        point("unroll", 2600, 18000, "non_dominated", steps=2),
    ]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def points_file(tmp_path):
    path = tmp_path / "pareto_points.csv"
    write_points(path)
    return path


def test_load_converts_numbers_and_adds_gib(points_file):
    rows = plot.load_points(points_file)
    off = next(r for r in rows if r["variant"] == "off" and r["steps"] == 6)
    assert off["time_ms_mean"] == 4000.0
    assert off["mem_gib_mean"] == pytest.approx(73000 / 1024)
    assert off["fits"] is True
    failed = next(r for r in rows if r["variant"] == "off+compile")
    assert failed["fits"] is False and failed["mem_gib_mean"] is None


def test_split_by_steps(points_file):
    rows = plot.load_points(points_file)
    assert list(plot.split_by_steps(rows)) == [2, 6]
    assert list(plot.split_by_steps(rows, {6})) == [6]


def test_frontier_staircase_is_sorted_and_monotone(points_file):
    rows = plot.load_points(points_file)
    path = plot.frontier_path(plot.split_by_steps(rows)[6])
    memories = [m for m, _ in path]
    times = [t for _, t in path]
    assert memories == sorted(memories)
    assert times == sorted(times, reverse=True)  # more memory, less time
    # Only variants marked non_dominated are on it
    assert len(path) == 5 and path[0][1] == 7500  # unroll is the memory floor


def test_partial_unroll_chain_runs_from_off_to_unroll(points_file):
    rows = plot.load_points(points_file)
    chain = plot.partial_path(plot.split_by_steps(rows)[6])["unroll"]
    assert [p["variant"] for p in chain] == [
        "off", "unroll@k3", "unroll@k1", "unroll",
    ]  # fmt: skip


def test_point_styles_do_not_rely_on_colour_alone(points_file):
    rows = plot.load_points(points_file)
    by_name = {r["variant"]: r for r in plot.split_by_steps(rows)[6]}
    assert plot.point_style(by_name["off"])[0] is True
    assert plot.point_style(by_name["selective"])[0] is False  # hollow = tie
    filled, colour, role = plot.point_style(by_name["unroll+selective"])
    assert filled and role == "dominated"
    assert plot.point_style(by_name["off"])[1] != colour


def test_failed_variants_are_reported(points_file):
    rows = plot.load_points(points_file)
    six = plot.split_by_steps(rows)[6]
    assert plot.failed_variants(six) == ["off+compile"]
    # A crash is not an out-of-memory result and must not be reported as one
    assert plot.no_result_variants(six) == ["unroll+compile"]
    table = plot.table_rows(plot.split_by_steps(rows))
    assert any(
        r["variant"] == "off+compile" and r["role"] == "did not fit"
        for r in table
    )


def test_launches_summary(points_file):
    by_steps = plot.split_by_steps(plot.load_points(points_file))
    assert plot.launches_summary(by_steps) == "8 launches per point"


def test_main_writes_files(points_file, tmp_path):
    pytest.importorskip("matplotlib")
    out = tmp_path / "plots"
    code = plot.main(
        ["--points", str(points_file), "--out_dir", str(out), "--table"]
    )
    assert code == 0
    for name in ("pareto.png", "pareto.pdf"):
        assert (out / name).stat().st_size > 1000
    assert len((out / "pareto_table.csv").read_text().splitlines()) == 12


def test_main_without_data_fails_cleanly(tmp_path):
    empty = tmp_path / "empty.csv"
    with open(empty, "w", newline="") as handle:
        csv.DictWriter(handle, fieldnames=FIELDS).writeheader()
    assert plot.main(["--points", str(empty)]) == 2
