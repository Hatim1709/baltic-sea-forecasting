"""
Short verdict on whether --compile_layers works together with checkpointing.

Reads the session folders written by run_ckpt_policy_benchmark.py (each has a
launches.csv and one folder per launch with its train.log) and prints one line
per launch and a PASS / FAIL line. A launch passes when it completed, the audit
of the event counters found no problem and, if the session had an `off`
launch, the loss differs from it by less than LOSS_LIMIT (compiling reorders
floating-point arithmetic, so a tiny difference is expected).

A launch that stopped with torch.utils.checkpoint.CheckpointError is named as
such (the training command can still exit with code 0, the audit catches it).

For every launch that failed it prints a REASON and a FIX (see DIAGNOSES),
and at the end one line per policy saying whether --compile_layers can be used
with it. The exit code is 0 only if everything passed, so a job script or a
shell can act on the result at once. Also writes compile_support.json next to
the first session folder when --json is given.

Usage:
    python compile_ckpt_verdict.py [--json FILE] SESSION_DIR [SESSION_DIR ...]
Needs only the standard library.
"""

# Standard library
import csv
import json
import sys
from pathlib import Path

LOSS_LIMIT = 1e-2


# (text in the log, reason, fix). The first match wins.
DIAGNOSES = (
    (
        "does not work with --ckpt_policy",
        "Known combination: train_model refused it at start-up (nested "
        "step + per-layer checkpoints with --compile_layers).",
        "Use the policy without +compile, or unroll / internal / latent "
        "with +compile. The check job lifts the refusal with "
        "NJORD_ALLOW_COMPILE_NESTED=1 to test it.",
    ),
    (
        "CheckpointError",
        "PyTorch's check of checkpoint recomputation failed: the recomputed "
        "layer saved a different set of tensors than the original forward "
        "pass (A100, torch 2.6: 750 against 585 tensors). Measured so far "
        "only for NESTED policies (step block with per-layer blocks "
        "inside); unroll, internal and latent each work with compile.",
        "Use this policy without --compile_layers. train_model now refuses "
        "the nested combinations at once. To repair it: send the traceback "
        "(grep -A12 CheckpointError train.log) and the torch version.",
    ),
    (
        "OutOfMemoryError",
        "The GPU ran out of memory (not a compile problem).",
        "Use fewer steps or a smaller --width for this check.",
    ),
    (
        "BackendCompilerFailed",
        "The compiler backend (Inductor/Triton) failed on this policy. If "
        "other +compile launches of the same job passed, gcc and triton "
        "are fine and the policy is the cause (seen for the selective "
        "policies on torch 2.8).",
        "Use this policy without --compile_layers (train_model refuses the "
        "selective ones at once). To repair it: send the LOG line above and "
        "the traceback (grep -a -B3 -A25 BackendCompilerFailed train.log).",
    ),
    (
        "Unsupported",
        "torch.compile could not trace a layer (graph break treated as "
        "an error).",
        "Send the first traceback lines of train.log; a code change in the "
        "layer's _forward_impl may be needed.",
    ),
    (
        "RuntimeError",
        "A runtime error stopped the run.",
        "Send the last 40 lines of train.log.",
    ),
)


def last_error_line(text):
    """The last 'SomeError: message' line of a log, shortened, or ''"""
    found = ""
    for line in text.splitlines():
        head = line.strip().split(":", 1)[0]
        if head.endswith(("Error", "Exception", "Failed")) and ":" in line:
            found = line.strip()
    return found[:200]


def diagnose(text, row):
    """(reason, fix) for a failed launch, from the log and the CSV row"""
    for key, reason, fix in DIAGNOSES:
        if key in text:
            return reason, fix
    if row["status"] == "timeout":
        return (
            "The launch took longer than the timeout (compiling 21 layers "
            "is slow on a busy GPU).",
            "Run the benchmark with a larger --timeout (seconds).",
        )
    if " rows, expected " in (row.get("audit_problems") or ""):
        return (
            "The run ended before all updates were done (fewer updates "
            "than requested): the data ran out or the process stopped.",
            "Look at the end of train.log. With the sample data an epoch "
            "has only 6 samples at T=6; the runner now uses epochs of 5 "
            "batches (fixed 2026-12-18).",
        )
    if row.get("audit_problems"):
        return (
            "The event counters do not match the policy: the policy did not "
            "do what was requested.",
            "Send launches.csv (column audit_problems).",
        )
    return (
        "Unknown; the log has no known error text.",
        "Send the last 40 lines of train.log.",
    )


def launch_verdict(session, row):
    """(passed, note) of one row of launches.csv"""
    log = Path(session) / row["run"] / "train.log"
    text = log.read_text(errors="replace") if log.exists() else ""
    notes = []
    if "CheckpointError" in text:
        notes.append("CheckpointError (recompute saved other tensors)")
    if row["status"] != "completed":
        notes.append(f"status {row['status']}")
    if row.get("audit_problems"):
        notes.append("audit: " + row["audit_problems"][:80])
    diff = row.get("max_rel_loss_diff_vs_off", "")
    if diff not in ("", None):
        try:
            if float(diff) > LOSS_LIMIT:
                notes.append(f"loss differs from off by {float(diff):.2e}")
        except ValueError:
            pass
    return (not notes), "; ".join(notes) or "ok"


def _number(text):
    """a CSV number rounded to a whole number, or - if empty"""
    try:
        return f"{float(text):.0f}"
    except (TypeError, ValueError):
        return "-"


def report(sessions):
    lines, failures, support = [], 0, {}
    for session in sessions:
        path = Path(session) / "launches.csv"
        if not path.exists():
            lines.append(f"{session}: no launches.csv (nothing ran?)")
            failures += 1
            continue
        lines.append(f"== {session}")
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            passed, note = launch_verdict(session, row)
            failures += not passed
            lines.append(
                f"  {'PASS' if passed else 'FAIL'}  T={row['forecast_steps']}"
                f"  {row['policy']:<24} {row['status']:<13}"
                f" {_number(row['mean_ms']):>6} ms"
                f" {_number(row['peak_allocated_mib']):>6} MiB  {note}"
            )
            if not passed:
                log = Path(session) / row["run"] / "train.log"
                text = log.read_text(errors="replace") if log.exists() else ""
                reason, fix = diagnose(text, row)
                logged = last_error_line(text)
                if logged:
                    lines.append(f"        LOG:    {logged}")
                lines.append(f"        REASON: {reason}")
                lines.append(f"        FIX:    {fix}")
            if row["policy"].endswith("+compile"):
                key = row["policy"][: -len("+compile")]
                entry = support.setdefault(key, {"ok": 0, "broken": 0})
                entry["ok" if passed else "broken"] += 1
    if support:
        lines.append("")
        lines.append("--compile_layers together with each policy:")
        for key, entry in sorted(support.items()):
            lines.append(
                f"  {key:<20} "
                + (
                    "WORKS"
                    if not entry["broken"]
                    else "BROKEN"
                    + (
                        f" in {entry['broken']} of "
                        f"{entry['broken'] + entry['ok']} launches"
                    )
                )
            )
    lines.append("")
    lines.append(
        "VERDICT: PASS (compile works with checkpointing in these runs)"
        if not failures
        else f"VERDICT: FAIL ({failures} launch(es) with problems, see above)"
    )
    return "\n".join(lines), failures, support


def main(argv=None):
    args = list(argv if argv is not None else sys.argv[1:])
    json_path = None
    if "--json" in args:
        index = args.index("--json")
        json_path = args[index + 1]
        del args[index : index + 2]
    if not args:
        raise SystemExit(__doc__)
    text, failures, support = report(args)
    print(text)
    if json_path:
        Path(json_path).write_text(
            json.dumps(support, indent=2) + "\n", encoding="utf-8"
        )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
