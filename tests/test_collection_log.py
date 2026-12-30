"""The record of garbage collections per training update.

The recorder is loaded by path: it must not need Lightning or the rest of
the package. The Lightning callback is tested where Lightning is installed.
"""

# Standard library
import gc
import importlib.util
import json
from pathlib import Path

# Third-party
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "collection_log",
    Path(__file__).resolve().parents[1] / "neural_lam" / "collection_log.py",
)
collection_log = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(collection_log)


class Clock:
    """A clock that returns the listed times in order."""

    def __init__(self, *times):
        self.times = list(times)

    def __call__(self):
        return self.times.pop(0)


def collect(recorder, generation):
    recorder("start", {"generation": generation})
    recorder("stop", {"generation": generation, "collected": 0})


def test_collections_are_attributed_to_the_update_they_begin_in():
    # between updates: one full collection of 100 ms; inside the update: a
    # short one, a full one of 250 ms and a long one of generation 1
    clock = Clock(
        1.0,
        1.1,  # full collection before the update
        2.0,  # update begins
        2.1,
        2.1005,  # generation 0, 0.5 ms
        2.2,
        2.45,  # generation 2, 250 ms
        2.5,
        2.503,  # generation 1, 3 ms
        2.8,  # update ends
        3.0,  # second update begins
        3.5,  # and ends
    )
    recorder = collection_log.CollectionRecorder("log", clock=clock)
    collect(recorder, 2)
    recorder.begin_update()
    for generation in (0, 2, 1):
        collect(recorder, generation)
    first = recorder.end_update(epoch=0, batch=0)
    recorder.begin_update()
    second = recorder.end_update(epoch=0, batch=1)

    assert first["epoch"] == 0 and first["batch"] == 0
    assert first["ms"] == pytest.approx(800)
    assert first["full_ms"] == pytest.approx([250])
    assert first["other_listed_ms"] == pytest.approx([3])
    assert first["collections"] == 3
    assert first["collections_ms"] == pytest.approx(253.5)
    assert first["between"]["full_ms"] == pytest.approx([100])
    assert first["between"]["collections"] == 1
    assert second["full_ms"] == [] and second["collections"] == 0
    assert second["between"]["collections"] == 0

    summary = recorder.summary()
    assert summary["updates"] == 2 and summary["full_collections"] == 1
    assert summary["updates_with_full_collection"] == 1
    assert summary["mean_ms"] == pytest.approx(650)
    assert summary["mean_ms_without_full_collection"] == pytest.approx(500)
    assert summary["share_of_update_time_in_full_collections"] == (
        pytest.approx(250 / 1300)
    )
    assert summary["full_collections_between_updates"] == 1
    # the first update left out as start-up
    assert recorder.summary(skip=1)["full_collections"] == 0
    assert recorder.summary(skip=5) == {
        **recorder.summary(skip=5),
        "updates": 0,
        "skipped": 2,
    }


def test_updates_carry_time_stamps_and_the_time_since_the_previous():
    # three updates of 300 ms; 200 ms pass between the first two, an epoch
    # ends after the second, and the third begins 5 s later
    recorder = collection_log.CollectionRecorder(
        "log",
        clock=Clock(10.0, 10.3, 10.5, 10.8, 15.8, 16.1),
        wall=Clock(1000.0, 1000.3, 1000.5, 1000.8, 1005.8, 1006.1),
    )
    recorder.begin_update()
    first = recorder.end_update(epoch=0, batch=0)
    recorder.begin_update()
    second = recorder.end_update(epoch=0, batch=1)
    recorder.end_epoch()
    recorder.begin_update()
    third = recorder.end_update(epoch=1, batch=0)

    assert first["since_previous_ms"] is None
    assert (first["start_unix"], first["end_unix"]) == (1000.0, 1000.3)
    assert second["since_previous_ms"] == pytest.approx(200)
    assert (second["start_unix"], second["end_unix"]) == (1000.5, 1000.8)
    # the pause across the end of an epoch is not a wait for a batch
    assert third["since_previous_ms"] is None
    assert third["start_unix"] == 1005.8

    summary = recorder.summary()
    assert summary["mean_ms_since_previous_update"] == pytest.approx(200)
    assert summary["median_ms_since_previous_update"] == pytest.approx(200)
    # none of the remaining updates has a predecessor in its epoch
    assert recorder.summary(skip=2)["mean_ms_since_previous_update"] is None


def test_end_without_begin_records_nothing():
    recorder = collection_log.CollectionRecorder("log")
    assert recorder.end_update() is None and recorder.updates == []
    with pytest.raises(ValueError):
        collection_log.CollectionRecorder("default")


def test_a_real_full_collection_is_recorded_and_the_hook_removed():
    recorder = collection_log.CollectionRecorder("log")
    before = len(gc.callbacks)
    recorder.start()
    recorder.start()  # a later phase of the same run
    assert len(gc.callbacks) == before + 1
    recorder.begin_update()
    gc.collect()
    record = recorder.end_update(batch=0)
    recorder.stop()
    assert len(record["full_ms"]) == 1 and record["full_ms"][0] >= 0
    assert len(gc.callbacks) == before
    gc.collect()
    assert recorder._events == []


def test_off_switches_the_collector_off_and_back_on(tmp_path):
    assert gc.isenabled()
    recorder = collection_log.CollectionRecorder("off")
    try:
        recorder.start()
        assert not gc.isenabled() and gc.get_freeze_count() > 0
        recorder.begin_update()
        garbage = [[] for _ in range(5000)]  # would trigger generation 0
        del garbage
        record = recorder.end_update(batch=0)
        assert record["collections"] == 0
        assert recorder.summary()["collector_enabled"] is False
    finally:
        recorder.stop()
        gc.unfreeze()
    assert gc.isenabled()
    path = recorder.write(tmp_path / "sub" / "log.json", rank=3)
    written = json.loads(path.read_text())
    assert written["rank"] == 3 and written["summary"]["mode"] == "off"
    assert len(written["updates"]) == 1


def test_freeze_is_a_callback_and_not_a_mode_of_the_recorder():
    with pytest.raises(ValueError, match="mode"):
        collection_log.CollectionRecorder("freeze")


def test_freeze_callback_freezes_after_the_first_update_and_releases():
    pytest.importorskip("pytorch_lightning")
    callback = collection_log.freeze_callback()
    before = gc.get_freeze_count()
    try:
        callback.on_fit_end(None, None)  # nothing frozen yet
        assert gc.get_freeze_count() == before
        callback.on_train_batch_end(None, None, None, None, 0)
        frozen = gc.get_freeze_count()
        assert frozen > before and gc.isenabled()
        later = [[] for _ in range(100)]  # objects of later updates
        callback.on_train_batch_end(None, None, None, None, 1)
        assert gc.get_freeze_count() <= frozen  # they stay collectable
        del later
    finally:
        callback.on_exception(None, None, None)
    assert gc.get_freeze_count() == 0


def test_lightning_callback_writes_one_record_per_update(tmp_path):
    pl = pytest.importorskip("pytorch_lightning")
    # Third-party
    import torch

    class Model(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(3, 1)

        def training_step(self, batch, batch_idx):
            return self.layer(batch[0]).square().mean()

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.1)

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.ones(8, 3)), batch_size=2
    )
    recorder = collection_log.CollectionRecorder("log")
    trainer = pl.Trainer(
        max_epochs=2,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        callbacks=[collection_log.lightning_callback(recorder, tmp_path, 1)],
    )
    trainer.fit(Model(), loader)
    written = json.loads(
        (tmp_path / "garbage-collection-rank0.json").read_text()
    )
    assert len(written["updates"]) == 8 and written["world_size"] == 1
    assert (
        written["deterministic_algorithms"]
        is torch.are_deterministic_algorithms_enabled()
    )
    assert [u["batch"] for u in written["updates"]] == [0, 1, 2, 3] * 2
    # the time since the previous update, within an epoch only
    without = [u["since_previous_ms"] is None for u in written["updates"]]
    assert without == [True, False, False, False] * 2
    starts = [u["start_unix"] for u in written["updates"]]
    assert starts == sorted(starts)
    assert all(u["end_unix"] >= u["start_unix"] for u in written["updates"])
    assert written["cpus_available"] >= 1 and "loader_workers" in written
    assert written["summary"]["updates"] == 7
    assert recorder not in gc.callbacks
