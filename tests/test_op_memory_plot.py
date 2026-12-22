"""Tests of benchmarks/op_memory_plot.py on synthetic traces (no GPU, no torch)"""

# Standard library
import json
import sys
from pathlib import Path

# Third-party
import pytest

pytest.importorskip("matplotlib")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import op_memory_plot as plot  # noqa: E402

GIB = 2**30
BASE = 3 * GIB  # weights and optimizer, the baseline


def make_trace(forward, backward, policy="off", jitter=0, k=-1):
    """
    Trace with `forward` rising ops of +0.05 GiB and a backward phase that is
    the list of memory levels (GiB above baseline) after each backward op.
    """
    levels = [0.05 * (i + 1) for i in range(forward)] + list(backward)
    allocated = [int(BASE + g * GIB) + jitter for g in levels]
    names = ["aten.mm.default", "aten.add.Tensor"]
    ids = [i % 2 for i in range(len(allocated))]
    return {
        "meta": {
            "policy": policy,
            "ckpt_unroll_steps": k,
            "peak_sampled_mib": max(allocated) / 2**20,
            "peak_true_mib": max(allocated) / 2**20 + 40,
        },
        "baseline_bytes": BASE,
        "backward_start": forward,
        "op_names": names,
        "op_ids": ids,
        "allocated_bytes": allocated,
    }


def write(root, folder, trace):
    path = Path(root) / folder
    path.mkdir(parents=True)
    (path / "op_memory.json").write_text(json.dumps(trace))


@pytest.fixture
def results(tmp_path):
    # off: peak right at the end of forward (40 * 0.05 = 2.0 GiB)
    down = [2.0 - 0.04 * i for i in range(1, 30)]
    # unroll: lower forward, peak in backward (recompute) at 1.2 GiB
    hump = [0.6 + 0.02 * i for i in range(30)] + [0.5] * 10
    for launch in (1, 2, 3):
        write(
            tmp_path,
            f"off_r{launch}",
            make_trace(40, down, "off", launch * 1024),
        )
        write(tmp_path, f"unroll_r{launch}", make_trace(12, hump, "unroll"))
    return tmp_path


def test_groups_in_policy_order_with_launch_counts(results):
    groups = plot.load_traces(results)
    assert list(groups) == ["off", "unroll"]
    assert [len(v) for v in groups.values()] == [3, 3]


def test_peak_value_phase_and_deviation(results):
    groups = plot.load_traces(results)
    off = plot.summarize("off", groups["off"])
    unroll = plot.summarize("unroll", groups["unroll"])
    assert off["peak_gib"] == pytest.approx(2.0, abs=1e-3)
    assert off["peak_phase"] == "forward" and off["peak_index"] == 39
    assert unroll["peak_phase"] == "backward"
    assert unroll["peak_gib"] == pytest.approx(0.6 + 0.02 * 29, abs=1e-3)
    assert off["identical_ops"] and off["n"] == 3
    # the launches differ by 1 and 2 KiB in the synthetic data
    assert off["max_dev_mib"] == pytest.approx(2048 / 2**20 * 1, abs=1e-3)
    assert unroll["max_dev_mib"] == 0
    assert off["peak_true_over_sampled_mib"] == pytest.approx(40)


def test_different_operation_sequences_are_reported(tmp_path):
    first = make_trace(10, [0.4, 0.3])
    second = make_trace(10, [0.4, 0.3])
    ids = second["op_ids"]
    ids[3], ids[4] = ids[4], ids[3]  # two adjacent operations swap places
    write(tmp_path, "off_r1", first)
    write(tmp_path, "off_r2", second)
    summary = plot.summarize("off", plot.load_traces(tmp_path)["off"])
    assert not summary["identical_ops"]
    difference = summary["first_difference"]
    assert difference["index"] == 3
    assert difference["reference_folder"] == "off_r1"
    assert difference["other_folder"] == "off_r2"
    assert difference["reference"] != difference["other"]
    # a swap of two ops: same operations, different order
    assert summary["same_operations"] and summary["distinct_orders"] == 2
    assert summary["positions_moved"] == 2
    assert "different order" in plot._caption([summary])


def test_different_operations_give_a_warning(tmp_path):
    first = make_trace(10, [0.4, 0.3])
    second = make_trace(10, [0.4, 0.3])
    second["op_ids"][3] = 1 - second["op_ids"][3]
    write(tmp_path, "off_r1", first)
    write(tmp_path, "off_r2", second)
    summary = plot.summarize("off", plot.load_traces(tmp_path)["off"])
    assert not summary["same_operations"]
    assert "WARNING" in plot._caption([summary])


def test_different_lengths_give_first_difference_at_the_end(tmp_path):
    write(tmp_path, "off_r1", make_trace(10, [0.4, 0.3]))
    write(tmp_path, "off_r2", make_trace(10, [0.4, 0.3, 0.2]))
    summary = plot.summarize("off", plot.load_traces(tmp_path)["off"])
    assert summary["first_difference"]["index"] == 12
    assert summary["first_difference"]["reference"] == "(end)"
    assert (summary["operations_min"], summary["operations_max"]) == (12, 13)


def test_partial_unroll_label():
    meta = {"policy": "unroll", "ckpt_unroll_steps": 1}
    assert plot.policy_label("x_r1", meta) == "unroll@k1"
    assert plot.policy_label("unroll-internal_r2", {}) == "unroll+internal"


def test_main_writes_table_and_figures(results, capsys):
    out = results / "plots"
    assert plot.main([str(results), "--out_dir", str(out)]) == 0
    for name in (
        "op_memory_panels.png",
        "op_memory_panels.pdf",
        "op_memory_overlay.png",
        "op_memory_overlay.pdf",
        "op_memory_table.csv",
    ):
        assert (out / name).stat().st_size > 0, name
    table = (out / "op_memory_table.csv").read_text().splitlines()
    assert table[0].startswith("policy,launches,operations")
    assert len(table) == 3 and table[1].startswith("off,3,")
    text = capsys.readouterr().out
    assert "peak_gib_above_baseline" in text and "backward" in text


def test_empty_folder_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        plot.main([str(tmp_path)])
