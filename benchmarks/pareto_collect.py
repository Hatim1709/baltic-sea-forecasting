"""
Turn the raw launches of the Pareto study into the tables the plot needs.

Reads (found automatically under --root, or given explicitly):
  launches.csv        one per benchmark session (run_ckpt_policy_benchmark.py)
  roofline_*.json     one per launch of roofline_probe.py
  forward_work.json   from forward_work.py (work counts + phase times)
Writes to --output_dir:
  pareto_points.csv       one row per (rollout length, variant): time and
                          memory with 95 % bootstrap intervals, spread and
                          drift diagnostics, Pareto status
  pareto_ratios.csv       paired ratios against `off` inside each session
  roofline_ceilings.json  measured peak bandwidth / compute with intervals
  roofline_bounds.json    lower bounds on forward/backward time from the
                          ceilings and the counted work, and how far the
                          measured time is from them
  collect_report.txt      what was found, what is missing or failed

Statistics (docs/benchmarking.md, Hoefler & Belli):
* The sample unit is the LAUNCH (fresh process). Its mean update time and its
  peak memory are one observation each; updates inside a launch are never
  treated as independent.
* 95 % percentile-bootstrap interval of the mean over launches (10,000
  draws, whole launches resampled, fixed seed per point). Intervals from few
  launches are approximate; the report lists skew and drift so that a reader
  can judge. Memory is nearly deterministic, so its interval is tiny; the
  min..max over launches is reported next to it.
* Ratios use aggregated costs (ratio of sums over matched repeats), never an
  average of per-launch ratios.
* Pareto status uses the intervals: a variant is `dominated` only if another
  variant is better on BOTH axes with non-overlapping intervals.
Failed (out-of-memory) variants stay in the table as failures.
"""

# Standard library
import argparse
import csv
import json
import math
import random
import statistics
import sys
import zlib
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pareto_design as design  # noqa: E402

COMPUTE_KERNEL = "matmul_bf16"
STREAM_KERNEL = "copy_fp32"
GATHER_KERNEL = "gather_bf16"
SCATTER_KERNEL = "scatter_add_bf16"


# -------------------------------------------------------------- statistics


def bootstrap_ci(values, statistic, seed, draws=design.BOOTSTRAP_DRAWS):
    """95 % percentile bootstrap interval, resampling whole observations"""
    if len(values) < 2:
        return None, None
    rng = random.Random(seed)
    stats = sorted(
        statistic([rng.choice(values) for _ in values]) for _ in range(draws)
    )
    return stats[int(0.025 * draws)], stats[int(0.975 * draws) - 1]


def point_seed(*parts):
    """Deterministic seed for one table row (hash() is salted per process)"""
    key = "|".join(str(p) for p in parts).encode()
    return design.ANALYSIS_SEED + zlib.crc32(key) % 1_000_000


def skewness(values):
    n = len(values)
    if n < 3:
        return None
    mean = statistics.mean(values)
    spread = statistics.pstdev(values)
    if spread == 0:
        return 0.0
    return sum(((v - mean) / spread) ** 3 for v in values) / n


def mean_or_none(values):
    return statistics.mean(values) if values else None


# ------------------------------------------------------------------ reading


def read_launches(path, stage=None):
    """Rows of one launches.csv with numbers converted and the stage added"""
    path = Path(path)
    stage = stage or path.parent.name
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row = dict(raw)
            row["stage"] = stage
            row["steps"] = int(float(row["forecast_steps"]))
            row["repeat"] = int(float(row["repeat"]))
            for key in ("mean_ms", "peak_allocated_mib", "peak_reserved_mib"):
                row[key] = float(row[key]) if row.get(key) not in (None, "") else None
            row["order"] = int(row["run"].split("_")[0])
            rows.append(row)
    return rows


# Files this collector writes itself; they match the roofline probe pattern
# but are results, not probe data (a second collect over the same folder used
# to read them back and crash)
OWN_OUTPUTS = ("roofline_bounds.json", "roofline_ceilings.json")


def discover(root, output_dir=None):
    root = Path(root)
    skip = Path(output_dir).resolve() if output_dir else None

    def keep(path):
        if skip is not None and skip in path.resolve().parents:
            return False
        return ".attempt-" not in str(path)

    launches = sorted(p for p in root.rglob("launches.csv") if keep(p))
    roofline = sorted(
        p
        for p in root.rglob("roofline_*.json")
        if p.name not in OWN_OUTPUTS and keep(p)
    )
    work = sorted(p for p in root.rglob("forward_work.json") if keep(p))
    return launches, roofline, work


# ------------------------------------------------------------------ points


def point_row(steps, variant, rows, planned, target):
    """Summary of all launches of one (steps, variant)"""
    done = [r for r in rows if r["status"] == "completed"]
    done.sort(key=lambda r: (r["stage"], r["order"]))
    n_oom = sum(r["status"] == "oom" for r in rows)
    n_bad = sum(r["status"] not in ("completed", "oom") for r in rows)
    times = [r["mean_ms"] for r in done]
    mem = [r["peak_allocated_mib"] for r in done]
    reserved = [r["peak_reserved_mib"] for r in done]
    base = variant.replace("+compile", "")
    k = None
    if "@k" in base:
        base, _, digits = base.rpartition("@k")
        k = int(digits)
    out = {
        "steps": steps,
        "variant": variant,
        "base_policy": base,
        "unroll_k": k,
        "compile": variant.endswith("+compile"),
        "stages": ";".join(sorted({r["stage"] for r in rows})),
        "n_planned": planned,
        "n_completed": len(done),
        "n_oom": n_oom,
        "n_failed_other": n_bad,
        "fits": len(done) > 0,
    }
    if not done:
        return out
    seed = point_seed(steps, variant)
    t_low, t_high = bootstrap_ci(times, statistics.mean, seed)
    m_low, m_high = bootstrap_ci(mem, statistics.mean, seed + 1)
    t_mean, m_mean = statistics.mean(times), statistics.mean(mem)
    half = (t_high - t_low) / 2 if t_low is not None else None
    half_index = len(done) // 2
    drift = None
    if len(done) >= 4:
        first, second = times[:half_index], times[-half_index:]
        drift = 100 * (statistics.mean(second) / statistics.mean(first) - 1)
    by_stage = defaultdict(list)
    for r in done:
        by_stage[r["stage"]].append(r["mean_ms"])
    out.update(
        time_ms_mean=t_mean,
        time_ms_ci_low=t_low,
        time_ms_ci_high=t_high,
        time_rel_half_width=(half / t_mean) if half is not None else None,
        precision_ok=(half / t_mean <= target) if half is not None else False,
        time_ms_median=statistics.median(times),
        time_ms_min=min(times),
        time_ms_max=max(times),
        time_cv_pct=(
            100 * statistics.stdev(times) / t_mean if len(times) > 1 else None
        ),
        time_skew=skewness(times),
        time_drift_pct_second_vs_first_half=drift,
        peak_alloc_mib_mean=m_mean,
        peak_alloc_mib_ci_low=m_low,
        peak_alloc_mib_ci_high=m_high,
        peak_alloc_mib_min=min(mem),
        peak_alloc_mib_max=max(mem),
        peak_reserved_mib_max=max(reserved),
        session_means_ms=";".join(
            f"{s}:{statistics.mean(v):.1f}" for s, v in sorted(by_stage.items())
        ),
    )
    return out


def dominates(a, b, robust):
    """
    Does point `a` beat point `b` on both axes (time and memory)?
    robust=True needs the intervals to be disjoint on both axes (a's upper
    end below b's lower end); robust=False compares the means only.
    """
    if robust:
        keys = (
            ("time_ms_ci_high", "time_ms_ci_low"),
            ("peak_alloc_mib_ci_high", "peak_alloc_mib_ci_low"),
        )
        if any(a.get(x) is None or b.get(y) is None for x, y in keys):
            return False
        return all(a[x] < b[y] for x, y in keys)
    t_a, t_b = a["time_ms_mean"], b["time_ms_mean"]
    m_a, m_b = a["peak_alloc_mib_mean"], b["peak_alloc_mib_mean"]
    return t_a <= t_b and m_a <= m_b and (t_a < t_b or m_a < m_b)


def classify(points, column, subset):
    """
    Add `column` (status) and `column`_by (who dominates) to the points in
    `subset` (a predicate on the point). Points outside it get None.
    """
    for p in points:  # every point has the columns, even if not classified
        p[column] = None
        p[column + "_by"] = None
    for steps in {p["steps"] for p in points}:
        group = [
            p for p in points
            if p["steps"] == steps and p["fits"] and subset(p)
        ]
        for p in group:
            robust = [q["variant"] for q in group
                      if q is not p and dominates(q, p, True)]
            point = [q["variant"] for q in group
                     if q is not p and dominates(q, p, False)]
            if robust:
                p[column] = "dominated"
                p[column + "_by"] = ";".join(sorted(robust))
            elif point:
                p[column] = "dominated_means_only"
                p[column + "_by"] = ";".join(sorted(point))
            else:
                p[column] = "non_dominated"
                p[column + "_by"] = ""


def planned_by_point(launches, study="pareto"):
    """{(steps, variant): launches planned over ALL stages that list it}"""
    planned = defaultdict(int)
    for _, steps, variant, count in design.planned_launches(
        launches, study=study
    ):
        planned[(steps, variant)] += count
    return planned


def build_points(
    rows, launches, target=design.PRECISION_TARGET, study="pareto"
):
    planned = planned_by_point(launches, study)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["steps"], row["policy"])].append(row)
    points = [
        point_row(steps, variant, group, planned.get((steps, variant)), target)
        for (steps, variant), group in groups.items()
    ]
    points.sort(key=lambda p: (p["steps"], p["variant"]))
    classify(points, "frontier_eager", lambda p: not p["compile"])
    classify(points, "frontier_all", lambda p: True)
    return points


# ------------------------------------------------------------------ ratios


def build_ratios(rows):
    """Paired ratios vs `off` within every (stage, steps)"""
    out = []
    groups = defaultdict(list)
    for row in rows:
        if row["status"] == "completed":
            groups[(row["stage"], row["steps"])].append(row)
    for (stage, steps), group in sorted(groups.items()):
        off = {r["repeat"]: r for r in group if r["policy"] == "off"}
        for variant in sorted({r["policy"] for r in group} - {"off"}):
            mine = {r["repeat"]: r for r in group if r["policy"] == variant}
            keys = sorted(set(mine) & set(off))
            if not keys:
                continue
            pairs = [
                (mine[k]["mean_ms"], off[k]["mean_ms"],
                 mine[k]["peak_allocated_mib"], off[k]["peak_allocated_mib"])
                for k in keys
            ]
            def time_ratio(sample):
                return sum(p[0] for p in sample) / sum(p[1] for p in sample)

            def mem_ratio(sample):
                return sum(p[2] for p in sample) / sum(p[3] for p in sample)

            seed = point_seed(stage, steps, variant)
            t_low, t_high = bootstrap_ci(pairs, time_ratio, seed)
            m_low, m_high = bootstrap_ci(pairs, mem_ratio, seed + 1)
            out.append(
                {
                    "stage": stage,
                    "steps": steps,
                    "variant": variant,
                    "n_pairs": len(pairs),
                    "time_ratio_vs_off": time_ratio(pairs),
                    "time_ratio_ci_low": t_low,
                    "time_ratio_ci_high": t_high,
                    "mem_ratio_vs_off": mem_ratio(pairs),
                    "mem_ratio_ci_low": m_low,
                    "mem_ratio_ci_high": m_high,
                }
            )
    return out


# ---------------------------------------------------------------- roofline


def roofline_ceilings(paths):
    """
    Pool roofline_probe launches: per kernel, the median of the launch
    medians with a bootstrap interval over launches, and the best block of
    any launch.
    """
    per_kernel = defaultdict(list)
    best = defaultdict(float)
    units, devices = {}, set()
    for path in paths:
        data = json.loads(Path(path).read_text("utf-8"))
        devices.add(data["device"])
        for name, row in data["kernels"].items():
            per_kernel[name].append(row["median_rate"])
            best[name] = max(best[name], row["best_rate"])
            units[name] = row["unit"]
    result = {"devices": sorted(devices), "kernels": {}}
    for name, medians in per_kernel.items():
        low, high = bootstrap_ci(
            medians, statistics.median, point_seed("roof", name)
        )
        result["kernels"][name] = {
            "unit": units[name],
            "n_launches": len(medians),
            "ceiling_median_of_launch_medians": statistics.median(medians),
            "ci_low": low,
            "ci_high": high,
            "best_block_any_launch": best[name],
        }
    return result


def roofline_bounds(ceilings, work_paths):
    """
    Time lower bounds of each phase from the counted work and the measured
    ceilings: time >= max(FLOP / peak compute, bytes / bandwidth).
    Several bandwidth ceilings are tried and all are reported: streaming
    (optimistic) and gather/scatter (what message passing can reach).
    """
    out = []
    kernels = ceilings["kernels"]

    def rate(name):
        row = kernels.get(name)
        return row["ceiling_median_of_launch_medians"] if row else None

    peak = rate(COMPUTE_KERNEL)
    bandwidth = {
        name: rate(name)
        for name in (STREAM_KERNEL, GATHER_KERNEL, SCATTER_KERNEL)
        if rate(name)
    }
    for path in work_paths:
        data = json.loads(Path(path).read_text("utf-8"))
        meta = data["meta"]
        for phase in ("forward", "backward", "optimizer", "update"):
            if phase not in data["work"]:
                continue
            total = data["work"][phase]["total"]
            measured = meta.get(f"{phase}_ms_mean")
            entry = {
                "file": str(path),
                "policy": meta["policy"],
                "steps": meta["ar_steps_train"],
                "width": meta["hidden_dim"],
                "phase": phase,
                "matmul_gflop": total["flops"] / 1e9,
                "traffic_gib_model": total["bytes_model"] / 2**30,
                "traffic_gib_naive": total["bytes_naive"] / 2**30,
                "intensity_flop_per_byte": total["intensity_flop_per_byte_model"],
                "measured_ms": measured,
                "bounds": {},
            }
            compute_ms = (
                1000 * total["flops"] / (peak * 1e12) if peak else None
            )
            entry["compute_bound_ms"] = compute_ms
            for name, gbs in bandwidth.items():
                memory_ms = 1000 * total["bytes_model"] / (gbs * 1e9)
                bound = max(memory_ms, compute_ms or 0)
                entry["bounds"][name] = {
                    "memory_bound_ms": memory_ms,
                    "lower_bound_ms": bound,
                    "fraction_of_bound": (bound / measured) if measured else None,
                    "max_speedup_if_at_bound": (measured / bound) if measured else None,
                }
            out.append(entry)
    return out


# -------------------------------------------------------------------- main


def write_csv(path, rows, fields=None):
    if not rows:
        return
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def completeness_report(points, launches, study="pareto"):
    """Lines describing what is missing, failed or imprecise"""
    lines = []
    seen = {(p["steps"], p["variant"]): p for p in points}
    for (steps, variant), count in planned_by_point(launches, study).items():
        point = seen.get((steps, variant))
        if point is None:
            lines.append(f"MISSING  T={steps} {variant}: no launches found")
        elif point["n_completed"] < count and not point["n_oom"]:
            lines.append(
                f"SHORT    T={steps} {variant}: {point['n_completed']} of "
                f"{count} launches completed"
            )
    for p in points:
        if p["n_oom"]:
            lines.append(
                f"OOM      T={p['steps']} {p['variant']}: {p['n_oom']} "
                "launch(es) ran out of memory (kept as a result)"
            )
        if p["n_failed_other"]:
            lines.append(
                f"FAILED   T={p['steps']} {p['variant']}: "
                f"{p['n_failed_other']} launch(es) failed/timed out/failed "
                "the audit - look at them before using this point"
            )
        if p["fits"] and not p.get("precision_ok"):
            lines.append(
                f"PRECISION T={p['steps']} {p['variant']}: relative "
                f"half-width {p.get('time_rel_half_width')} above the "
                f"{design.PRECISION_TARGET:.0%} target or too few launches "
                "for an interval"
            )
        drift = p.get("time_drift_pct_second_vs_first_half")
        if drift is not None and abs(drift) > 100 * (
            p.get("time_rel_half_width") or 0.05
        ):
            lines.append(
                f"DRIFT    T={p['steps']} {p['variant']}: second half of the "
                f"launches {drift:+.1f}% vs first half (check collection order)"
            )
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--root", help="study output folder to search")
    parser.add_argument("--launches", nargs="*", default=[],
                        help="launches.csv files (stage = parent folder name,"
                        " or file stem when the file is not called launches.csv)")
    parser.add_argument("--roofline", nargs="*", default=[])
    parser.add_argument("--work", nargs="*", default=[])
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--design_launches", type=int,
                        default=design.DEFAULT_LAUNCHES,
                        help="launches per variant the design asked for")
    parser.add_argument("--study", default="pareto",
                        choices=[*design.STUDIES, *design.COMBINED],
                        help="design the launches belong to (pareto_design.py)")
    args = parser.parse_args(argv)

    launches, roofline, work = [], list(args.roofline), list(args.work)
    if args.root:
        found = discover(args.root, args.output_dir)
        launches += found[0]
        roofline += found[1]
        work += found[2]
    launches += [Path(p) for p in args.launches]
    if not launches:
        raise SystemExit("no launches.csv found")
    rows = []
    for path in launches:
        stage = path.stem if path.name != "launches.csv" else None
        rows += read_launches(path, stage)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    points = build_points(rows, args.design_launches, study=args.study)
    write_csv(out / "pareto_points.csv", points)
    ratios = build_ratios(rows)
    write_csv(out / "pareto_ratios.csv", ratios)

    report = [f"{len(rows)} launches from {len(launches)} session file(s)"]
    ceilings = None
    if roofline:
        ceilings = roofline_ceilings(roofline)
        (out / "roofline_ceilings.json").write_text(
            json.dumps(ceilings, indent=1)
        )
        report.append(
            f"roofline ceilings from {len(roofline)} probe launch(es) on "
            f"{ceilings['devices']}"
        )
        if len(ceilings["devices"]) > 1:
            report.append("WARNING  probe launches come from different devices")
    if ceilings and work:
        bounds = roofline_bounds(ceilings, work)
        (out / "roofline_bounds.json").write_text(json.dumps(bounds, indent=1))
        report.append(f"roofline bounds for {len(bounds)} phase(s)")
    report += completeness_report(
        points, args.design_launches, args.study
    )
    report.append("")
    report.append(
        f"{'T':>2} {'variant':<26}{'n':>3}{'time ms [95% CI]':>34}"
        f"{'peak MiB':>10}  status"
    )
    for p in points:
        if not p["fits"]:
            # Say why: a launch that ran out of memory is a result; one that
            # failed (crash, audit, timeout) is not
            reason = (
                "out of memory"
                if p["n_oom"]
                else f"no result ({p['n_failed_other']} failed)"
            )
            report.append(f"{p['steps']:>2} {p['variant']:<26}{'0':>3}"
                          f"{reason:>34}")
            continue
        report.append(
            f"{p['steps']:>2} {p['variant']:<26}{p['n_completed']:>3}"
            f"{p['time_ms_mean']:>14.1f} [{p['time_ms_ci_low'] or 0:.1f}, "
            f"{p['time_ms_ci_high'] or 0:.1f}]"
            f"{p['peak_alloc_mib_mean']:>10.0f}  {p.get('frontier_eager') or '-'}"
        )
    text = "\n".join(report) + "\n"
    (out / "collect_report.txt").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
