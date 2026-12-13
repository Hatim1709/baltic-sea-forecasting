"""Repair epoch counters that make Lightning skip the first epoch of a resume.

A Lightning checkpoint stores, under ``loops/fit_loop/epoch_progress``, how
many epochs were made ready, started, processed and completed: once over the
whole run (``total``) and once for the current run (``current``). When a fit
resumes from it, pytorch-lightning 2.6.0 decides two things from them:

- ``FitLoop.restarting`` is set when ``current.ready`` or ``current.started``
  differs from ``current.processed``: an epoch was begun and not processed.
  The epoch loop then keeps the batch counters of the checkpoint, so that the
  epoch continues where it stopped.
- ``FitLoop.update_restart_stage`` names where the epoch stopped (on its
  start, in its middle, on its end) from the ``total`` counters, each case by
  an exact pattern of differences of 0 and 1.

A consistent checkpoint either is not restarting or matches one of the three
patterns. The authors' ``njord.ckpt`` is neither: ``total.ready`` 698 against
``total.processed`` 689, from an earlier run of theirs, and ``current.ready``
690 against ``current.processed`` 689. Lightning then restarts without a
stage: the first epoch of the fit takes the batch counters of the epoch that
the checkpoint ended, and ends at once when those reached the epoch length
(findings log F-053, F-059). Every checkpoint written by a run that started
from such a file has counters of the same kind, so every resume of it lost
its first epoch: the epoch count went on, the updates did not.

``repair_epoch_progress`` recognises such counters and replaces them by
those of a checkpoint written at the end of epoch ``checkpoint["epoch"]``,
which is what ``LastCheckpoint`` writes. The fit then starts the next epoch
with all of its batches. Consistent counters are left alone, so a checkpoint
written in the middle of an epoch still resumes in that epoch.

Only the standard library is used, so the function can be tested without
the training stack.
"""

KEYS = ("ready", "started", "processed", "completed")


def lightning_restarts(progress):
    """True when Lightning 2.6.0 resumes inside an unfinished epoch."""
    current = progress["current"]
    return any(
        current[key] != current["processed"] for key in ("ready", "started")
    )


def restart_stage_found(progress):
    """True when the ``total`` counters match one of Lightning's three
    restart stages (on the start, in the middle, on the end of an epoch)."""
    total = progress["total"]
    ready, started = total["ready"], total["started"]
    processed, completed = total["processed"], total["completed"]
    return (
        (started == ready - 1 and processed == started
         and completed == processed)
        or (started == ready and processed == started - 1
            and completed == processed)
        or (started == ready and processed == started
            and completed == processed - 1)
    )


def repair_epoch_progress(checkpoint):
    """Make the epoch counters of ``checkpoint`` consistent, in place.

    Returns a one-line description of the change, or None if the counters
    were consistent (or the checkpoint has none).
    """
    try:
        progress = checkpoint["loops"]["fit_loop"]["epoch_progress"]
        epoch = int(checkpoint["epoch"])
        if not all(
            key in progress[part] for part in ("total", "current")
            for key in KEYS
        ):
            return None
    except (KeyError, TypeError, ValueError):
        return None
    if not lightning_restarts(progress) or restart_stage_found(progress):
        return None
    before = {part: dict(progress[part]) for part in ("total", "current")}
    end_of_epoch = {
        "ready": epoch + 1,
        "started": epoch + 1,
        "processed": epoch + 1,
        "completed": epoch,
    }
    for part in ("total", "current"):
        progress[part].update(end_of_epoch)
    return (
        f"epoch counters {before} do not describe a state that Lightning can "
        f"resume from (its first epoch would train nothing); resuming as "
        f"after the end of epoch {epoch}"
    )
