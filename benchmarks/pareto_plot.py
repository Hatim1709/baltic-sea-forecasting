"""
Draw the memory/time Pareto plot from `pareto_points.csv`
(written by pareto_collect.py).

One panel per rollout length T. Every checkpoint variant is one point:

  x  peak GPU memory allocated (GiB)      lower is better
  y  time per training update (ms)        lower is better

Following the presentation advice of the course (Hoefler & Belli, "Scientific
benchmarking of parallel computing systems"):

* Each point carries its 95 % bootstrap confidence interval on BOTH axes
  (cross bars). The unit of the interval is the launch (a fresh process), see
  pareto_collect.py. Memory is nearly deterministic, so its bar is often as
  small as the marker; the plot says so in the caption instead of hiding it.
* The number of launches behind every point is in its label's data table
  (--table) and the caption states the method.
* Variants that did not fit in memory are listed in the panel, not dropped.
* The frontier is the staircase through the variants that no other variant
  beats on both axes with a non-overlapping interval.

Marks (colour never carries meaning alone, every point is also labelled):

  filled blue circle   on the frontier
  hollow blue circle   better than a frontier point on the means only, but
                       the intervals overlap: a tie, not a proven dominance
  filled grey circle   dominated (another variant is better on both axes with
                       non-overlapping intervals)
  square               compiled layers (+compile)
  grey thin line       partial unroll path unroll@k1 ... unroll@kN, which
                       moves from the `off` corner towards the `unroll` corner

Usage:
  python benchmarks/pareto_plot.py --points collect/pareto_points.csv \
      --out_dir plots [--steps 2 6] [--capacity_gib 80] [--table]

Writes pareto.png (screen), pareto.pdf (report, vector) and, with --table, a
pareto_table.csv with the numbers behind the plot.
"""

# Standard library
import argparse
import csv
import functools
import random
import re
import sys
import textwrap
from pathlib import Path

# Light surface only (static image: one mode is enough)
BLUE = "#257de0"
GREY = "#8a8a8a"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e6e6e6"

STATUS_COLUMN = "frontier_all"  # all variants, compile variants included
PATH_RE = re.compile(r"^(unroll|latent)@k(\d+)$")


# ----------------------------------------------------------------- reading


def _num(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def load_points(path):
    """Rows of pareto_points.csv with numbers converted; GiB columns added"""
    rows = []
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            for key, value in list(row.items()):
                if key.startswith(("time_ms", "peak_")) or key in (
                    "steps",
                    "n_planned",
                    "n_completed",
                    "n_oom",
                    "n_failed_other",
                    "unroll_k",
                ):
                    row[key] = _num(value)
            row["fits"] = row.get("fits") in ("True", "true", "1")
            for stat in ("mean", "ci_low", "ci_high"):
                mib = row.get(f"peak_alloc_mib_{stat}")
                row[f"mem_gib_{stat}"] = None if mib is None else mib / 1024
            rows.append(row)
    return rows


def split_by_steps(rows, only=None):
    """{T: rows} for the requested rollout lengths, in increasing order"""
    steps = sorted({int(r["steps"]) for r in rows if r["steps"] is not None})
    if only:
        steps = [s for s in steps if s in only]
    return {s: [r for r in rows if r["steps"] == s] for s in steps}


# ------------------------------------------------------------------ pieces


def frontier_path(points, status_column=STATUS_COLUMN):
    """
    Staircase (list of (memory, time)) through the non-dominated points,
    from the lowest memory to the highest. Plotted with 'steps-post': for a
    memory budget between two frontier points, the best time is the one of the
    cheaper point.
    """
    front = [
        p
        for p in points
        if p.get("fits")
        and p.get(status_column) == "non_dominated"
        and p.get("mem_gib_mean") is not None
        and p.get("time_ms_mean") is not None
    ]
    front.sort(key=lambda p: (p["mem_gib_mean"], p["time_ms_mean"]))
    path, best = [], None
    for p in front:
        if best is None or p["time_ms_mean"] < best:
            path.append((p["mem_gib_mean"], p["time_ms_mean"]))
            best = p["time_ms_mean"]
    return path


def partial_path(points):
    """
    Variants unroll@k1..kN (or latent@k...) sorted by k, each family with its
    full-step counterpart appended at the end and `off` at the start.
    Returns {family: [rows]}.
    """
    by_label = {p["variant"]: p for p in points if p.get("fits")}
    out = {}
    for family in ("unroll", "latent"):
        ks = sorted(
            (int(m.group(2)), label)
            for label in by_label
            for m in [PATH_RE.match(label)]
            if m and m.group(1) == family
        )
        if not ks:
            continue
        chain = []
        if "off" in by_label:
            chain.append(by_label["off"])
        chain.extend(by_label[label] for _, label in reversed(ks))
        if family in by_label:
            chain.append(by_label[family])
        out[family] = chain
    return out


def point_style(point, status_column=STATUS_COLUMN):
    """(filled, colour, role text) of a point"""
    status = point.get(status_column)
    if status == "non_dominated":
        return True, BLUE, "frontier"
    if status == "dominated_means_only":
        return False, BLUE, "tie within interval"
    return True, GREY, "dominated"


def failed_variants(points):
    """Variants whose launches ran out of memory (a result: it does not fit)"""
    return [
        p["variant"]
        for p in points
        if not p.get("fits") and (p.get("n_oom") or 0) > 0
    ]


def no_result_variants(points):
    """Variants without any completed launch that did NOT run out of memory
    (crash, failed audit, timeout): no result, not a statement about memory"""
    return [
        p["variant"]
        for p in points
        if not p.get("fits") and not (p.get("n_oom") or 0)
    ]


def table_rows(by_steps):
    """Numbers behind the plot, one row per drawn point"""
    out = []
    for steps, points in by_steps.items():
        for p in points:
            if not p.get("fits"):
                out.append(
                    {
                        "steps": steps,
                        "variant": p["variant"],
                        "role": "did not fit"
                        if p.get("n_oom")
                        else "failed, no result",
                        "launches": p.get("n_completed"),
                    }
                )
                continue
            out.append(
                {
                    "steps": steps,
                    "variant": p["variant"],
                    "role": point_style(p)[2],
                    "launches": int(p["n_completed"]),
                    "time_ms": round(p["time_ms_mean"], 1),
                    "time_ci_low": _round(p.get("time_ms_ci_low"), 1),
                    "time_ci_high": _round(p.get("time_ms_ci_high"), 1),
                    "mem_gib": round(p["mem_gib_mean"], 3),
                    "mem_ci_low": _round(p.get("mem_gib_ci_low"), 3),
                    "mem_ci_high": _round(p.get("mem_gib_ci_high"), 3),
                }
            )
    return out


def _round(value, digits):
    return None if value is None else round(value, digits)


# ---------------------------------------------------------------- drawing


def _hits(line, box):
    """Does the line (x0, y0, x1, y1) pass through the box?"""
    x0, y0, x1, y1 = line
    return any(
        box[0] <= x0 + t * (x1 - x0) <= box[2]
        and box[1] <= y0 + t * (y1 - y0) <= box[3]
        for t in (i / 20 for i in range(21))
    )


def _label_options(box, size, others, axes_box, scale):
    """
    Possible places of one label: list of (cost, offset, label box, line).
    `line` is the leader line of a label that is not next to its marker.
    """
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    width, height = size
    near = [(8, 6), (8, -6), (-8, 6), (-8, -6), (0, 10), (0, -10), (10, 0)]
    near.append((-10, 0))
    options = []
    for far in (1, 2, 3, 4.5, 6, 8, 10):
        for dx, dy in near:
            dx, dy = dx * far, dy * far
            left = cx + dx * scale - width * (0.5 if dx == 0 else dx < 0)
            low = cy + dy * scale - height * (0.5 if dy == 0 else dy < 0)
            rect = (left, low, left + width, low + height)
            line = None
            cost = 0.25 * far
            if (
                rect[0] < axes_box.x0
                or rect[2] > axes_box.x1
                or rect[1] < axes_box.y0
                or rect[3] > axes_box.y1
            ):
                cost += 100
            cost += 6 * sum(_overlap(rect, other) for other in others)
            if far == 1:
                # Closer to its own point than to any other one, otherwise
                # two neighbours look swapped
                own = _gap(rect, cx, cy)
                cost += 4 * any(
                    _gap(rect, (o[0] + o[2]) / 2, (o[1] + o[3]) / 2) < 1.3 * own
                    for o in others
                )
            else:
                line = (
                    cx,
                    cy,
                    min(max(cx, rect[0]), rect[2]),
                    min(max(cy, rect[1]), rect[3]),
                )
                cost += 0.5 + 4 * sum(_hits(line, other) for other in others)
            options.append((cost, (dx, dy), rect, line))
    return options


def _overlap(a, b):
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def _gap(rect, x, y):
    return (
        max(rect[0] - x, 0, x - rect[2]) ** 2
        + max(rect[1] - y, 0, y - rect[3]) ** 2
    ) ** 0.5


def _place_labels(ax, fig, items):
    """
    Place the labels so that they overlap neither each other nor a marker and
    can be matched to their point. Starting from several random orders, each
    label in turn moves to its best place given the others, until nothing
    improves; the best start wins (fixed seed). Labels away from their point
    get a thin leader line. items: [(x, y, text)] in data coordinates.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    scale = fig.dpi / 72  # points to pixels
    style = {"fontsize": 8.5, "color": INK}
    boxes, sizes = [], []
    for x, y, text in items:
        px, py = ax.transData.transform((x, y))
        half = 5 * scale
        boxes.append((px - half, py - half, px + half, py + half))
        label = ax.annotate(text, (x, y), **style)
        extent = label.get_window_extent(renderer)
        sizes.append((extent.width, extent.height))
        label.remove()
    axes_box = ax.get_window_extent(renderer)
    options = [
        _label_options(box, size, boxes[:i] + boxes[i + 1 :], axes_box, scale)
        for i, (box, size) in enumerate(zip(boxes, sizes))
    ]

    @functools.lru_cache(maxsize=None)
    def pair_cost(i, a, j, b):
        _, _, rect_a, line_a = options[i][a]
        _, _, rect_b, line_b = options[j][b]
        return (
            8 * _overlap(rect_a, rect_b)
            + (3 * _hits(line_a, rect_b) if line_a else 0)
            + (3 * _hits(line_b, rect_a) if line_b else 0)
        )

    def cost_of(i, a, choice):
        return options[i][a][0] + sum(
            pair_cost(i, a, j, b) if i < j else pair_cost(j, b, i, a)
            for j, b in enumerate(choice)
            if j != i
        )

    def total(choice):
        single = sum(options[i][a][0] for i, a in enumerate(choice))
        with_pairs = sum(cost_of(i, a, choice) for i, a in enumerate(choice))
        return (single + with_pairs) / 2

    rng = random.Random(0)
    best = None
    for _ in range(12):
        choice = [rng.randrange(8) for _ in items]
        for _ in range(20):
            before = list(choice)
            for i in rng.sample(range(len(items)), len(items)):
                choice[i] = min(
                    range(len(options[i])), key=lambda a: cost_of(i, a, choice)
                )
            if choice == before:
                break
        if best is None or total(choice) < total(best):
            best = choice
    for i, (x, y, text) in enumerate(items):
        _, (dx, dy), _, line = options[i][best[i]]
        ax.annotate(
            text,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center" if dx == 0 else "left" if dx > 0 else "right",
            va="center" if dy == 0 else "bottom" if dy > 0 else "top",
            zorder=6,
            arrowprops={"arrowstyle": "-", "color": GREY, "linewidth": 0.6}
            if line
            else None,
            **style,
        )


def draw_panel(ax, fig, steps, points, capacity_gib):
    ax.set_facecolor("white")
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(INK_SECONDARY)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)

    drawn = [p for p in points if p.get("fits")]
    # Partial-unroll paths first, underneath the markers
    for family, chain in partial_path(points).items():
        ax.plot(
            [p["mem_gib_mean"] for p in chain],
            [p["time_ms_mean"] for p in chain],
            color=GREY,
            linewidth=1.0,
            linestyle=(0, (4, 3)),
            zorder=2,
        )
    path = frontier_path(points)
    if path:
        xs = [m for m, _ in path]
        ys = [t for _, t in path]
        xmax = max(p["mem_gib_mean"] for p in drawn)
        ax.plot(
            xs + [xmax * 1.05],
            ys + [ys[-1]],
            color=BLUE,
            linewidth=1.6,
            drawstyle="steps-post",
            zorder=3,
        )
    labels = []
    for p in drawn:
        filled, colour, _ = point_style(p)
        x, y = p["mem_gib_mean"], p["time_ms_mean"]
        xerr = [
            [max(0.0, x - (p.get("mem_gib_ci_low") or x))],
            [max(0.0, (p.get("mem_gib_ci_high") or x) - x)],
        ]
        yerr = [
            [max(0.0, y - (p.get("time_ms_ci_low") or y))],
            [max(0.0, (p.get("time_ms_ci_high") or y) - y)],
        ]
        ax.errorbar(
            x,
            y,
            xerr=xerr,
            yerr=yerr,
            fmt="none",
            ecolor=colour,
            elinewidth=1.4,
            capsize=3,
            zorder=4,
        )
        ax.plot(
            x,
            y,
            "s" if str(p["variant"]).endswith("+compile") else "o",
            markersize=8,
            markerfacecolor=colour if filled else "white",
            markeredgecolor=colour,
            markeredgewidth=1.8,
            zorder=5,
        )
        labels.append((x, y, p["variant"]))
    show_capacity = (
        capacity_gib is not None
        and drawn
        and max(p["mem_gib_mean"] for p in drawn) > 0.75 * capacity_gib
    )
    if show_capacity:
        ax.axvline(
            capacity_gib, color=INK_SECONDARY, linewidth=1.0, zorder=1
        )
        ax.text(
            capacity_gib,
            1.0,
            " GPU memory",
            transform=ax.get_xaxis_transform(),
            ha="right",
            va="top",
            rotation=90,
            fontsize=8.5,
            color=INK_SECONDARY,
        )
    ax.set_xlim(left=0)
    ymax = max(p["time_ms_ci_high"] or p["time_ms_mean"] for p in drawn)
    ymin = min(p["time_ms_ci_low"] or p["time_ms_mean"] for p in drawn)
    pad = 0.12 * (ymax - ymin or ymax)
    ax.set_ylim(max(0, ymin - pad), ymax + pad)
    xmax = max(p["mem_gib_ci_high"] or p["mem_gib_mean"] for p in drawn)
    right = xmax * 1.12
    if show_capacity:  # keep the line and its text inside the panel
        right = max(right, capacity_gib * 1.02)
    ax.set_xlim(0, right)
    _place_labels(ax, fig, labels)
    ax.set_title(
        f"T = {steps} forecast step{'s' if steps != 1 else ''}",
        loc="left",
        fontsize=11,
        color=INK,
        fontweight="bold",
    )
    ax.set_xlabel("Peak GPU memory (GiB)", color=INK, fontsize=10)
    notes = []
    if failed_variants(points):
        notes.append("Out of memory: " + ", ".join(failed_variants(points)))
    if no_result_variants(points):
        notes.append(
            "Failed, no result: " + ", ".join(no_result_variants(points))
        )
    if notes:
        ax.text(
            0.99,
            0.02,
            "\n".join(notes),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.5,
            color=INK_SECONDARY,
        )


def make_figure(by_steps, capacity_gib=None, launches_text=None):
    # Third-party (imported here so the helpers above work without matplotlib)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(by_steps)
    # More points need more room for their labels
    height = 4.9 if max(map(len, by_steps.values())) <= 12 else 7.0
    fig, axes = plt.subplots(
        1, n, figsize=(5.4 * n, height), squeeze=False, facecolor="white"
    )
    for ax, (steps, points) in zip(axes[0], by_steps.items()):
        draw_panel(ax, fig, steps, points, capacity_gib)
    axes[0][0].set_ylabel("Time per training update (ms)", color=INK, fontsize=10)
    legend = (
        "Filled blue: on the frontier.  Hollow blue: tie with a frontier point "
        "(intervals overlap).  Grey: dominated.  Squares: compiled layers.\n"
        "Bars: 95 % bootstrap confidence interval over launches "
        "(fresh process per launch)"
        + (f"; {launches_text}" if launches_text else "")
        + ".  Dashed: partial unroll from `off` towards `unroll`.  "
        "Lower left is better."
    )
    # Wrap the caption to the figure width (about 15 characters per inch)
    legend = "\n".join(
        textwrap.fill(part, width=int(15 * 5.4 * n))
        for part in legend.split("\n")
    )
    lines = legend.count("\n") + 1
    fig.text(0.01, 0.005, legend, fontsize=8.5, color=INK_SECONDARY, va="bottom")
    fig.tight_layout(rect=(0, 0.17 * lines / height + 0.02, 1, 1))
    return fig


def launches_summary(by_steps):
    counts = sorted(
        {
            int(p["n_completed"])
            for pts in by_steps.values()
            for p in pts
            if p.get("fits") and p["n_completed"] is not None
        }
    )
    if not counts:
        return None
    if len(counts) == 1:
        return f"{counts[0]} launches per point"
    return f"{counts[0]} to {counts[-1]} launches per point"


# ------------------------------------------------------------------- main


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--points", required=True, help="pareto_points.csv")
    parser.add_argument("--out_dir", default="plots")
    parser.add_argument(
        "--steps",
        type=int,
        nargs="+",
        default=None,
        help="Rollout lengths to draw (default: all in the file)",
    )
    parser.add_argument(
        "--capacity_gib",
        type=float,
        default=80.0,
        help="GPU memory of the card, drawn when a point comes close "
        "(A100 80GB: 80; 0 to switch off)",
    )
    parser.add_argument(
        "--table",
        action="store_true",
        help="also write pareto_table.csv with the numbers behind the plot",
    )
    args = parser.parse_args(argv)

    rows = load_points(args.points)
    by_steps = split_by_steps(rows, set(args.steps) if args.steps else None)
    by_steps = {
        s: pts for s, pts in by_steps.items() if any(p.get("fits") for p in pts)
    }
    if not by_steps:
        print("No variant with data in", args.points, file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = make_figure(
        by_steps,
        capacity_gib=args.capacity_gib or None,
        launches_text=launches_summary(by_steps),
    )
    fig.savefig(out_dir / "pareto.png", dpi=200)
    fig.savefig(out_dir / "pareto.pdf")
    written = ["pareto.png", "pareto.pdf"]
    if args.table:
        table = table_rows(by_steps)
        fields = []
        for row in table:
            for key in row:
                if key not in fields:
                    fields.append(key)
        with open(out_dir / "pareto_table.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(table)
        written.append("pareto_table.csv")
    print("Wrote", ", ".join(str(out_dir / name) for name in written))
    return 0


if __name__ == "__main__":
    sys.exit(main())
