"""
Plot GPU memory against operation number for several checkpoint policies,
from the traces of op_memory_run.py (--trace_op_memory of train_model.py).

  python benchmarks/op_memory_plot.py RESULTS_DIR [--out_dir D]

RESULTS_DIR holds one folder per launch with an op_memory.json. Launches of
the same policy are drawn together. Outputs in --out_dir (default
RESULTS_DIR/plots):

  op_memory_panels.png/.pdf   one panel per policy, same vertical scale, as in
                              the Jane Street article: memory above the
                              baseline after every operation, backward
                              shaded, peak marked
  op_memory_overlay.png/.pdf  all policies in one axes
  op_memory_table.csv         peak, where it occurs, spread over the launches

Reporting (course rules): n is the number of launches (fresh processes with
different seeds). The line is the median over launches and the band the
minimum and maximum, because n is small for a confidence interval. Memory
after an operation does not depend on timing, so the launches normally agree
exactly; the table gives the largest deviation (max_dev_mib) and whether the
sequence of operations was identical in every launch, instead of hiding it
behind error bars. Timing is NOT shown: the tracer slows the update down.
Memory is read after each operation, so a short-lived workspace inside one is
not seen (peak_true_over_sampled_mib shows how much was missed).
"""

# Standard library
import argparse
import collections
import csv
import json
import re
import sys
import textwrap
from pathlib import Path

# Third-party
import numpy as np

GIB = 2**30
MIB = 2**20

INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e6e6e6"
SHADE = "#eef0f3"
# Colour-vision-safe set (Okabe and Ito); every line is also labelled
COLOURS = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#000000",
]
ORDER = ["off", "unroll", "internal", "unroll+internal", "latent"]


# ------------------------------------------------------------------ loading


def policy_label(folder, meta):
    """'unroll', 'latent', 'unroll@k1', ... from the trace's own metadata"""
    policy = meta.get("policy")
    if not policy:  # fall back to the folder name written by op_memory_run
        policy = re.sub(r"_r\d+$", "", Path(folder).name).replace("-", "+")
    k = meta.get("ckpt_unroll_steps", -1)
    if policy in ("unroll", "latent") and k is not None and k >= 0:
        return f"{policy}@k{k}"
    return policy


def sort_key(label):
    base = label.split("@")[0]
    rank = ORDER.index(base) if base in ORDER else len(ORDER)
    return (rank, label)


def load_traces(root):
    """{label: [trace dict, ...]} for every op_memory.json below root"""
    groups = {}
    for path in sorted(Path(root).rglob("op_memory.json")):
        data = json.loads(path.read_text())
        label = policy_label(path.parent, data["meta"])
        names = data["op_names"]
        data["sequence"] = [names[i] for i in data["op_ids"]]
        data["folder"] = path.parent.name
        groups.setdefault(label, []).append(data)
    return dict(sorted(groups.items(), key=lambda item: sort_key(item[0])))


def first_difference(traces):
    """
    Where the operation sequences of the launches first differ.

    Returns None if all are identical, else a dict with the earliest index,
    the operation names found there (reference = first launch, other = the
    launch that differs) and the folders involved.
    """
    ref = traces[0]["sequence"]
    best = None
    for trace in traces[1:]:
        seq = trace["sequence"]
        common = min(len(ref), len(seq))
        index = next((i for i in range(common) if ref[i] != seq[i]), None)
        if index is None:
            if len(ref) == len(seq):
                continue
            index = common  # one sequence is a prefix of the other
        if best is None or index < best["index"]:
            best = {
                "index": index,
                "reference": ref[index] if index < len(ref) else "(end)",
                "other": seq[index] if index < len(seq) else "(end)",
                "reference_folder": traces[0]["folder"],
                "other_folder": trace["folder"],
            }
    return best


def summarize(label, traces):
    """Curves (GiB above baseline) and the numbers of one policy"""
    length = min(len(t["allocated_bytes"]) for t in traces)
    curves = np.array(
        [
            (np.array(t["allocated_bytes"][:length]) - t["baseline_bytes"])
            / GIB
            for t in traces
        ]
    )
    median, low, high = np.median(curves, 0), curves.min(0), curves.max(0)
    starts = [t["backward_start"] for t in traces]
    start = starts[0] if starts[0] is not None else None
    peak_index = int(np.argmax(median))
    per_launch_peaks = curves.max(1)
    first = traces[0]["sequence"]
    identical = all(t["sequence"] == first for t in traces)
    lengths = [len(t["sequence"]) for t in traces]
    counts = [collections.Counter(t["sequence"]) for t in traces]
    same_operations = all(c == counts[0] for c in counts)
    distinct_orders = len({tuple(t["sequence"]) for t in traces})
    moved = max(
        (
            sum(a != b for a, b in zip(first, t["sequence"]))
            for t in traces
            if len(t["sequence"]) == len(first)
        ),
        default=0,
    )
    difference = None if identical else first_difference(traces)
    true_over_sampled = [
        t["meta"]["peak_true_mib"] - t["meta"]["peak_sampled_mib"]
        for t in traces
        if "peak_true_mib" in t["meta"]
    ]
    return {
        "label": label,
        "n": len(traces),
        "operations": length,
        "median": median,
        "low": low,
        "high": high,
        "backward_start": start,
        "backward_start_equal": len(set(starts)) == 1,
        "identical_ops": identical,
        "same_operations": same_operations,
        "distinct_orders": distinct_orders,
        "positions_moved": moved,
        "operations_min": min(lengths),
        "operations_max": max(lengths),
        "first_difference": difference,
        "peak_index": peak_index,
        "peak_gib": float(median[peak_index]),
        "peak_phase": (
            "backward"
            if start is not None and peak_index >= start
            else "forward"
        ),
        "peak_min_gib": float(per_launch_peaks.min()),
        "peak_max_gib": float(per_launch_peaks.max()),
        "max_dev_mib": float((high - low).max() * 1024),
        "peak_true_over_sampled_mib": (
            float(np.median(true_over_sampled)) if true_over_sampled else None
        ),
    }


def table_rows(summaries):
    rows = []
    for s in summaries:
        rows.append(
            {
                "policy": s["label"],
                "launches": s["n"],
                "operations": s["operations"],
                "backward_starts_at_op": s["backward_start"],
                "peak_gib_above_baseline": f"{s['peak_gib']:.3f}",
                "peak_min_gib": f"{s['peak_min_gib']:.3f}",
                "peak_max_gib": f"{s['peak_max_gib']:.3f}",
                "peak_at_op": s["peak_index"],
                "peak_phase": s["peak_phase"],
                "max_dev_mib": f"{s['max_dev_mib']:.1f}",
                "operations_max": s["operations_max"],
                "same_operations_in_all_launches": s["identical_ops"],
                "same_operations_any_order": s["same_operations"],
                "distinct_orders": s["distinct_orders"],
                "positions_moved_max": s["positions_moved"],
                "first_difference_at_op": (
                    ""
                    if s["first_difference"] is None
                    else s["first_difference"]["index"]
                ),
                "peak_true_over_sampled_mib": (
                    ""
                    if s["peak_true_over_sampled_mib"] is None
                    else f"{s['peak_true_over_sampled_mib']:.1f}"
                ),
            }
        )
    return rows


def table_text(rows):
    columns = list(rows[0])
    widths = [max(len(c), *(len(str(r[c])) for r in rows)) for c in columns]
    lines = ["  ".join(c.ljust(w) for c, w in zip(columns, widths))]
    for row in rows:
        lines.append(
            "  ".join(str(row[c]).ljust(w) for c, w in zip(columns, widths))
        )
    return "\n".join(lines)


# ----------------------------------------------------------------- plotting


def _style(ax):
    ax.set_facecolor("white")
    ax.grid(True, axis="y", color=GRID, linewidth=0.8, zorder=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(INK_SECONDARY)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)


def _caption(summaries, width=150):
    ns = sorted({s["n"] for s in summaries})
    n = ns[0] if len(ns) == 1 else f"{ns[0]}-{ns[-1]}"
    same = all(s["identical_ops"] for s in summaries)
    reordered = not same and all(s["same_operations"] for s in summaries)
    dev = max(s["max_dev_mib"] for s in summaries)
    text = (
        f"Line: median of n={n} launches per policy (fresh processes, "
        f"different seeds), band: min to max. "
        + (
            "The operation sequence was identical in every launch; "
            if same
            else (
                "The same operations ran in every launch, but a few adjacent "
                "ones ran in a different order in some launches (up to "
                f"{max(s['positions_moved'] for s in summaries)} positions); "
                if reordered
                else "WARNING: the operations differed between launches; "
            )
        )
        + f"largest difference between launches {dev:.1f} MiB (curves are "
        "cut to the shortest launch). "
        "Memory is read after each operation; the tracer slows the run, so "
        "no timing is shown."
    )
    return textwrap.fill(text, width)


def plot_panels(summaries, path_base):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(summaries)
    cols = 2 if n > 1 else 1
    rows = (n + cols - 1) // cols
    top = max(float(s["high"].max()) for s in summaries) * 1.12
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(6.6 * cols, 3.0 * rows + 0.9),
        sharey=True,
        squeeze=False,
        facecolor="white",
    )
    reference = next((s for s in summaries if s["label"] == "off"), None)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax, s in zip(axes.flat, summaries):
        _style(ax)
        x = np.arange(s["operations"])
        if s["backward_start"] is not None:
            ax.axvspan(
                s["backward_start"],
                s["operations"] - 1,
                color=SHADE,
                zorder=0,
                linewidth=0,
            )
            ax.text(
                s["backward_start"] / 2,
                top * 0.04,
                "forward",
                ha="center",
                color=INK_SECONDARY,
                fontsize=9,
            )
            ax.text(
                (s["backward_start"] + s["operations"]) / 2,
                top * 0.04,
                "backward (includes recomputation)",
                ha="center",
                color=INK_SECONDARY,
                fontsize=9,
            )
        ax.fill_between(
            x,
            s["low"],
            s["high"],
            step="post",
            color=COLOURS[0],
            alpha=0.25,
            linewidth=0,
            zorder=2,
        )
        ax.step(
            x,
            s["median"],
            where="post",
            color=COLOURS[0],
            linewidth=1.6,
            zorder=3,
        )
        if reference is not None and s is not reference:
            ax.axhline(
                reference["peak_gib"],
                color=INK_SECONDARY,
                linewidth=1,
                linestyle=(0, (4, 3)),
                zorder=1,
            )
            ax.text(
                s["operations"] * 0.995,
                reference["peak_gib"],
                f"off: {reference['peak_gib']:.2f}",
                ha="right",
                va="bottom",
                color=INK_SECONDARY,
                fontsize=8.5,
            )
        ax.plot(
            s["peak_index"],
            s["peak_gib"],
            "o",
            color=COLOURS[1],
            markersize=6,
            zorder=4,
        )
        ax.axhline(
            s["peak_gib"],
            color=COLOURS[1],
            linewidth=1,
            linestyle=(0, (4, 3)),
            zorder=1,
        )
        ax.text(
            s["operations"] * 0.005,
            s["peak_gib"],
            f"peak {s['peak_gib']:.2f} GiB, op {s['peak_index']} "
            f"({s['peak_phase']})",
            ha="left",
            va="bottom",
            color=COLOURS[1],
            fontsize=9,
        )
        ax.set_title(
            f"{s['label']}  (n={s['n']})", color=INK, fontsize=10.5, loc="left"
        )
        ax.set_xlim(0, s["operations"] - 1)
        ax.set_ylim(0, top)
    for ax in axes[-1]:
        ax.set_xlabel("operation index", color=INK, fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylabel(
            "GiB above baseline\n(torch.cuda.memory_allocated)",
            color=INK,
            fontsize=9.5,
        )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.text(
        0.01,
        0.005,
        _caption(summaries, 170),
        fontsize=8.2,
        color=INK_SECONDARY,
        va="bottom",
    )
    for suffix in (".png", ".pdf"):
        fig.savefig(f"{path_base}{suffix}", dpi=200)
    plt.close(fig)


def plot_overlay(summaries, path_base):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.5, 5.0), facecolor="white")
    _style(ax)
    for index, s in enumerate(summaries):
        colour = COLOURS[index % len(COLOURS)]
        x = np.arange(s["operations"])
        ax.fill_between(
            x,
            s["low"],
            s["high"],
            step="post",
            color=colour,
            alpha=0.18,
            linewidth=0,
        )
        ax.step(
            x,
            s["median"],
            where="post",
            color=colour,
            linewidth=1.5,
            label=f"{s['label']}: peak {s['peak_gib']:.2f} GiB",
        )
        ax.plot(
            s["peak_index"],
            s["peak_gib"],
            "o",
            color=colour,
            markersize=6,
            markeredgecolor="white",
            zorder=4,
        )
        if s["backward_start"] is not None:
            ax.plot(
                s["backward_start"],
                s["median"][s["backward_start"]],
                "|",
                color=colour,
                markersize=14,
                markeredgewidth=2,
            )
    ax.set_xlabel(
        "operation index   (| marks where backward starts)",
        color=INK,
        fontsize=10,
    )
    ax.set_ylabel(
        "GiB above baseline (torch.cuda.memory_allocated)",
        color=INK,
        fontsize=10,
    )
    ax.set_xlim(0)
    ax.set_ylim(0)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.text(
        0.01,
        0.005,
        _caption(summaries, 125),
        fontsize=8.2,
        color=INK_SECONDARY,
        va="bottom",
    )
    for suffix in (".png", ".pdf"):
        fig.savefig(f"{path_base}{suffix}", dpi=200)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results_dir")
    parser.add_argument("--out_dir", default=None)
    parser.add_argument(
        "--policies",
        nargs="+",
        default=None,
        help="only these policies, in this order",
    )
    args = parser.parse_args(argv)

    groups = load_traces(args.results_dir)
    if args.policies:
        groups = {p: groups[p] for p in args.policies if p in groups}
    if not groups:
        raise SystemExit(f"no op_memory.json found below {args.results_dir}")
    summaries = [summarize(label, traces) for label, traces in groups.items()]
    out = Path(args.out_dir or Path(args.results_dir) / "plots")
    out.mkdir(parents=True, exist_ok=True)
    rows = table_rows(summaries)
    with open(
        out / "op_memory_table.csv", "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(table_text(rows))
    for s in summaries:
        d = s["first_difference"]
        if d is not None:
            print(
                f"\n{s['label']}: operation sequences differ "
                f"({s['distinct_orders']} distinct orders, "
                f"same operations: {s['same_operations']}, "
                f"{s['positions_moved']} positions moved) "
                f"({s['operations_min']} to {s['operations_max']} operations)"
                f"; first difference at op {d['index']}: "
                f"{d['reference_folder']} has {d['reference']}, "
                f"{d['other_folder']} has {d['other']}"
            )
    plot_panels(summaries, out / "op_memory_panels")
    plot_overlay(summaries, out / "op_memory_overlay")
    print(f"\nWritten to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
