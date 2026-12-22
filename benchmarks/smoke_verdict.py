"""
Verdict of the smoke test: did EVERY variant of the study run, pass its audit
and give numbers that can be plotted? Run before the expensive measurement.

The smoke test runs each variant of each stage of a study once with a short
measurement (5 updates, `smoke` stage of piora_pareto.sbatch). This script
reads those sessions (<root>/<stage>/launches.csv) and compares them with the
design (pareto_design.py):

  PASS   completed, audit passed, loss within LOSS_WARN of the `off` launch
  WARN   completed, but the loss differs more than LOSS_WARN from `off`
         (compiled layers reorder arithmetic, a small difference is normal)
  OOM    ran out of memory: a result, not a bug (prints which variant)
  FAIL   failed, timed out, failed the audit, missing, or loss differs more
         than LOSS_FAIL

It also prints, from the measured times, an estimate of the GPU hours of the
full study. Exit code 0 if nothing FAILed (and, with --no_oom, nothing ran out
of memory). Standard library only.

    python smoke_verdict.py --study nondet --root OUT/smoke [--json FILE]
"""

# Standard library
import argparse
import csv
import json
import sys
from pathlib import Path

# Local
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pareto_design as design  # noqa: E402

LOSS_WARN = 1e-2
LOSS_FAIL = 1e-1
EXTRA_UPDATES = design.MEASURED - 5  # the smoke test measures 5 updates


def newest_session(stage_dir):
    """The newest session folder of a stage (the folder itself if it is one)"""
    stage_dir = Path(stage_dir)
    if (stage_dir / "launches.csv").exists():
        return stage_dir
    sessions = sorted(
        stage_dir.glob("ckpt_policy_*/launches.csv"),
        key=lambda path: path.stat().st_mtime,
    )
    return sessions[-1].parent if sessions else None


def read_rows(session):
    if session is None or not (session / "launches.csv").exists():
        return []
    with (session / "launches.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def judge(row):
    """(verdict, note) of one launch row; row None = no launch found"""
    if row is None:
        return "FAIL", "no launch found"
    status = row["status"]
    if status == "oom":
        return "OOM", "ran out of memory (a result if expected)"
    if status != "completed":
        note = row.get("audit_problems") or f"status {status}"
        return "FAIL", note
    diff = number(row.get("max_rel_loss_diff_vs_off"))
    if diff is not None and diff > LOSS_FAIL:
        return "FAIL", f"loss differs from off by {diff:.1e}"
    if diff is not None and diff > LOSS_WARN:
        return "WARN", f"loss differs from off by {diff:.1e}"
    return "PASS", ""


def estimate_hours(row, launches):
    """GPU hours of the planned launches of this variant"""
    seconds = number(row.get("process_seconds"))
    mean_ms = number(row.get("mean_ms"))
    if seconds is None or mean_ms is None:
        return 0.0
    return launches * (seconds + EXTRA_UPDATES * mean_ms / 1000) / 3600


def verdict(study, root, launches=None):
    spec = design.STUDIES[study]
    launches = launches or spec["launches"]
    lines, rows_out, hours = [], [], 0.0
    for stage, stage_spec in spec["stages"].items():
        session = newest_session(Path(root) / stage)
        by_variant = {r["policy"]: r for r in read_rows(session)}
        lines.append(
            f"\n--- {stage}  T={stage_spec['steps']}  "
            f"({len(stage_spec['variants'])} variants)"
        )
        for variant in stage_spec["variants"]:
            row = by_variant.get(variant)
            result, note = judge(row)
            hours_variant = estimate_hours(row, launches) if row else 0.0
            hours += hours_variant
            peak = number(row.get("peak_allocated_mib")) if row else None
            time_ms = number(row.get("mean_ms")) if row else None
            lines.append(
                f"{result:<5}{variant:<28}"
                f"{'' if time_ms is None else f'{time_ms:9.0f} ms'}"
                f"{'' if peak is None else f'{peak:10.0f} MiB'}"
                f"  {note}"
            )
            rows_out.append(
                {
                    "stage": stage,
                    "variant": variant,
                    "verdict": result,
                    "note": note,
                    "mean_ms": time_ms,
                    "peak_allocated_mib": peak,
                    "est_hours_full": hours_variant,
                }
            )
    counts = {
        name: sum(r["verdict"] == name for r in rows_out)
        for name in ("PASS", "WARN", "OOM", "FAIL")
    }
    return lines, rows_out, counts, hours


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--study", required=True, choices=list(design.STUDIES))
    parser.add_argument("--root", required=True, help="folder with <stage>/")
    parser.add_argument("--launches", type=int, default=None)
    parser.add_argument("--json", default=None)
    parser.add_argument(
        "--no_oom",
        action="store_true",
        help="count out-of-memory launches as failures too",
    )
    args = parser.parse_args(argv)
    lines, rows, counts, hours = verdict(args.study, args.root, args.launches)
    print("\n".join(lines))
    failed = counts["FAIL"] + (counts["OOM"] if args.no_oom else 0)
    print(
        f"\nSMOKE TEST {'FAIL' if failed else 'PASS'}: "
        f"{counts['PASS']} pass, {counts['WARN']} warn, {counts['OOM']} out "
        f"of memory, {counts['FAIL']} fail"
    )
    print(
        f"Estimated GPU time of the full {args.study} study: "
        f"{hours:.1f} h (from the smoke launches, an estimate)"
    )
    if counts["OOM"]:
        print(
            "Out-of-memory variants are results; check that they are the "
            "ones you expect (for example off at 0.25 degree)."
        )
    if args.json:
        Path(args.json).write_text(
            json.dumps(
                {"study": args.study, "counts": counts, "est_hours": hours,
                 "variants": rows},
                indent=1,
            )
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
