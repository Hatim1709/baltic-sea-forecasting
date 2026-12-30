"""Python's garbage collector during training: keep it short, or record it.

A full (generation 2) collection of the Python interpreter stops the process
for as long as it takes to visit every tracked object. Inside a training
update that time is part of the update, and in a graph-parallel instance the
other ranks wait for it at the next collective.

``train_model --garbage_collection`` selects what happens:

* ``freeze``   (default) after the first update of a fit, all objects that
               exist then are moved out of the collector's reach
               (``gc.freeze``). Cycle collection stays on for objects created
               later, so it stays correct and becomes short;
* ``default``  nothing: the interpreter's collector as it is;
* ``log``      as ``default``, with a record of every collection;
* ``off``      as ``log``, with the collector switched off during fitting.

The record is diagnostic. With ``log`` and ``off`` the GPU is synchronised at
the start and at the end of every update so that the update time is a wall
time.

Every update also carries the time of day at its start and end
(``start_unix``, ``end_unix``) and the time since the previous update of the
same process ended (``since_previous_ms``): fetching the batch, moving it to
the device and whatever the trainer does between two updates. The ranks of
one node share a clock, so their records can be laid side by side; a rank
that begins an update later than its peers shows in ``start_unix``.
"""

# Standard library
import gc
import json
import statistics
import time
from pathlib import Path

MODES = ("log", "off")
# A collection shorter than this is counted, not listed
LISTED_FROM_MS = 1.0


class CollectionRecorder:
    """Collections of this process, attributed to training updates."""

    def __init__(self, mode="log", clock=time.perf_counter, wall=time.time):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.clock = clock
        self.wall = wall
        self.updates = []
        self._events = []
        self._collection_start = None
        self._update_start = None
        self._update_start_unix = None
        self._previous_end = None
        self._since_previous_ms = None
        self._active = False

    # -- the interpreter's hook ------------------------------------------
    def __call__(self, phase, info):
        if phase == "start":
            self._collection_start = self.clock()
        elif self._collection_start is not None:
            self._events.append(
                {
                    "generation": info["generation"],
                    "start": self._collection_start,
                    "ms": 1000 * (self.clock() - self._collection_start),
                }
            )
            self._collection_start = None

    # -- life cycle --------------------------------------------------------
    def start(self):
        """Apply the mode and begin recording; a second call does nothing."""
        if self._active:
            return
        self._active = True
        if self.mode == "off":
            gc.collect()
            gc.freeze()
            gc.disable()
        gc.callbacks.append(self)

    def stop(self):
        """End recording and switch the collector back on."""
        if not self._active:
            return
        self._active = False
        if self in gc.callbacks:
            gc.callbacks.remove(self)
        if self.mode == "off":
            gc.enable()

    # -- updates -----------------------------------------------------------
    def begin_update(self):
        self._update_start = self.clock()
        self._update_start_unix = self.wall()
        self._since_previous_ms = (
            None
            if self._previous_end is None
            else 1000 * (self._update_start - self._previous_end)
        )

    def end_epoch(self):
        """The next update's ``since_previous_ms`` would span the epoch's
        end (validation, saving); leave it empty instead."""
        self._previous_end = None

    def end_update(self, **labels):
        """Close the update begun last and attribute the collections to it.

        Collections that began before the update (data loading, validation,
        logging since the previous update) are counted under ``between``.
        """
        if self._update_start is None:
            return None
        end = self.clock()
        end_unix = self.wall()
        self._previous_end = end
        events, self._events = self._events, []
        inside = [e for e in events if e["start"] >= self._update_start]
        before = [e for e in events if e["start"] < self._update_start]
        record = {
            **labels,
            "ms": 1000 * (end - self._update_start),
            "start_unix": self._update_start_unix,
            "end_unix": end_unix,
            "since_previous_ms": self._since_previous_ms,
            "full_ms": [e["ms"] for e in inside if e["generation"] == 2],
            "other_listed_ms": [
                e["ms"]
                for e in inside
                if e["generation"] != 2 and e["ms"] >= LISTED_FROM_MS
            ],
            "collections": len(inside),
            "collections_ms": sum(e["ms"] for e in inside),
            "between": {
                "full_ms": [e["ms"] for e in before if e["generation"] == 2],
                "collections": len(before),
                "collections_ms": sum(e["ms"] for e in before),
            },
        }
        self.updates.append(record)
        self._update_start = None
        return record

    # -- results -----------------------------------------------------------
    def summary(self, skip=0):
        """Figures over the recorded updates, leaving out the first ``skip``."""
        updates = self.updates[skip:]
        result = {
            "mode": self.mode,
            "collector_enabled": gc.isenabled(),
            "thresholds": list(gc.get_threshold()),
            "frozen_objects": gc.get_freeze_count(),
            "updates": len(updates),
            "skipped": min(skip, len(self.updates)),
        }
        if not updates:
            return result
        times = [u["ms"] for u in updates]
        full = [ms for u in updates for ms in u["full_ms"]]
        with_full = [u for u in updates if u["full_ms"]]
        without_full = [u["ms"] for u in updates if not u["full_ms"]]
        waits = [
            u["since_previous_ms"]
            for u in updates
            if u.get("since_previous_ms") is not None
        ]
        result.update(
            {
                "mean_ms": statistics.mean(times),
                "median_ms": statistics.median(times),
                "full_collections": len(full),
                "updates_with_full_collection": len(with_full),
                "mean_full_collection_ms": (
                    statistics.mean(full) if full else None
                ),
                "max_full_collection_ms": max(full) if full else None,
                "share_of_update_time_in_full_collections": sum(full)
                / sum(times),
                "share_of_update_time_in_all_collections": sum(
                    u["collections_ms"] for u in updates
                )
                / sum(times),
                "mean_ms_without_full_collection": (
                    statistics.mean(without_full) if without_full else None
                ),
                "full_collections_between_updates": sum(
                    len(u["between"]["full_ms"]) for u in updates
                ),
                "collections_ms_between_updates": sum(
                    u["between"]["collections_ms"] for u in updates
                ),
                "mean_ms_since_previous_update": (
                    statistics.mean(waits) if waits else None
                ),
                "median_ms_since_previous_update": (
                    statistics.median(waits) if waits else None
                ),
            }
        )
        return result

    def write(self, path, skip=0, **labels):
        """Write summary and per-update records as JSON; returns the path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    **labels,
                    "summary": self.summary(skip),
                    "updates": self.updates,
                },
                indent=1,
            )
            + "\n"
        )
        return path


def freeze_callback():
    """A Lightning callback that freezes the collector after set-up.

    After the first update of a fit rather than before it: compiled layers,
    optimizer state and data loader workers exist by then. When the fit ends
    the objects are given back, so that whatever belonged to this phase of
    the training can be collected.
    """
    # Third-party
    import pytorch_lightning as pl

    class FrozenCollector(pl.Callback):
        """gc.freeze after the first update, gc.unfreeze after the fit."""

        def __init__(self):
            self.frozen = False

        def on_train_batch_end(
            self, trainer, pl_module, outputs, batch, batch_idx
        ):
            if not self.frozen:
                gc.collect()
                gc.freeze()
                self.frozen = True

        def _release(self):
            if self.frozen:
                gc.unfreeze()
                self.frozen = False

        def on_fit_end(self, trainer, pl_module):
            self._release()

        def on_exception(self, trainer, pl_module, exception):
            self._release()

    return FrozenCollector()


def lightning_callback(recorder, directory, skip=5):
    """A Lightning callback that feeds ``recorder`` from a fit.

    One file per rank, ``garbage-collection-rank<r>.json`` in ``directory``,
    is written when fitting ends; the summary leaves out the first ``skip``
    updates (start-up). Lightning is imported here so that the recorder can
    be used and tested without it.
    """
    # Standard library
    import os

    # Third-party
    import pytorch_lightning as pl
    import torch

    class GarbageCollectionLog(pl.Callback):
        """Time every training update and record its collections."""

        def __init__(self):
            self.recorder = recorder
            self.directory = Path(directory)

        @staticmethod
        def _synchronise(pl_module):
            if pl_module.device.type == "cuda":
                torch.cuda.synchronize(pl_module.device)

        def on_fit_start(self, trainer, pl_module):
            # After the callbacks listed before this one: the graph-parallel
            # runtime is installed, so its tables are frozen as well.
            self.recorder.start()

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            self._synchronise(pl_module)
            self.recorder.begin_update()

        def on_train_batch_end(
            self, trainer, pl_module, outputs, batch, batch_idx
        ):
            self._synchronise(pl_module)
            self.recorder.end_update(
                epoch=trainer.current_epoch, batch=batch_idx
            )

        def on_train_epoch_end(self, trainer, pl_module):
            self.recorder.end_epoch()

        def on_fit_end(self, trainer, pl_module):
            # Written before stop(): the summary states the collector as it
            # was while fitting
            path = self.recorder.write(
                self.directory
                / f"garbage-collection-rank{trainer.global_rank}.json",
                skip=skip,
                rank=trainer.global_rank,
                world_size=trainer.world_size,
                deterministic_algorithms=(
                    torch.are_deterministic_algorithms_enabled()
                ),
                loader_workers=getattr(trainer.datamodule, "num_workers", None),
                float32_matmul_precision=torch.get_float32_matmul_precision(),
                cpus_available=len(os.sched_getaffinity(0)),
            )
            if trainer.is_global_zero:
                print(
                    "[garbage-collection] "
                    + json.dumps(self.recorder.summary(skip))
                    + f" -> {path}"
                )
            self.recorder.stop()

    return GarbageCollectionLog()
