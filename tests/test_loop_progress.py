"""Resuming from a checkpoint whose epoch counters Lightning cannot place.

Findings log F-059: every run continued from the authors' ``njord.ckpt``
wrote checkpoints whose resume trained nothing in its first epoch. The loop
state below is that of ``njord.ckpt`` (epoch 689, step 68846), copied from
the file. CPU only.
"""

# Standard library
import copy
import tempfile
from pathlib import Path
from types import SimpleNamespace

# Third-party
import pytest
import pytorch_lightning as pl
import torch

# First-party
from neural_lam.loop_progress import (
    lightning_restarts,
    repair_epoch_progress,
    restart_stage_found,
)


def _progress(total, current):
    return {
        "total": dict(zip(("ready", "started", "processed", "completed"),
                          total)),
        "current": dict(zip(("ready", "started", "processed", "completed"),
                            current)),
    }


NJORD_EPOCH, NJORD_STEP = 689, 68846
NJORD_FIT_LOOP = {
    "state_dict": {},
    "epoch_loop.state_dict": {"_batches_that_stepped": 68844},
    "epoch_loop.batch_progress": {
        "total": {"ready": 68846, "completed": 68846, "started": 68846,
                  "processed": 68846},
        "current": {"ready": 6, "completed": 6, "started": 6,
                    "processed": 6},
        "is_last_batch": True,
    },
    "epoch_loop.scheduler_progress": {
        "total": {"ready": 699, "completed": 699},
        "current": {"ready": 1, "completed": 1},
    },
    "epoch_loop.automatic_optimization.state_dict": {},
    "epoch_loop.automatic_optimization.optim_progress": {
        "optimizer": {
            "step": {
                "total": {"ready": 68846, "completed": 68846},
                "current": {"ready": 6, "completed": 6},
            },
            "zero_grad": {
                "total": {"ready": 68846, "completed": 68846,
                          "started": 68846},
                "current": {"ready": 6, "completed": 6, "started": 6},
            },
        }
    },
    "epoch_loop.manual_optimization.state_dict": {},
    "epoch_loop.manual_optimization.optim_step_progress": {
        "total": {"ready": 0, "completed": 0},
        "current": {"ready": 0, "completed": 0},
    },
    "epoch_loop.val_loop.state_dict": {},
    "epoch_loop.val_loop.batch_progress": {
        "total": {"ready": 3, "completed": 3, "started": 3, "processed": 3},
        "current": {"ready": 3, "completed": 3, "started": 3,
                    "processed": 3},
        "is_last_batch": True,
    },
    "epoch_progress": _progress((698, 698, 689, 689), (690, 690, 689, 689)),
}


# ---------------------------------------------------------------- the function
@pytest.mark.parametrize(
    "total, current",
    [
        ((3, 3, 3, 2), (3, 3, 3, 2)),  # written in on_train_epoch_end
        ((1, 1, 0, 0), (1, 1, 0, 0)),  # inside an epoch (validation end)
        ((2, 1, 1, 1), (2, 1, 1, 1)),  # on the start of an epoch
        ((5, 5, 5, 5), (5, 5, 5, 5)),  # finished, not restarting
        ((9, 9, 5, 5), (5, 5, 5, 5)),  # odd totals, but not restarting
    ],
)
def test_consistent_counters_are_left_alone(total, current):
    checkpoint = {"epoch": 2, "loops": {"fit_loop": {
        "epoch_progress": _progress(total, current)}}}
    before = copy.deepcopy(checkpoint)
    assert repair_epoch_progress(checkpoint) is None
    assert checkpoint == before


def test_njord_counters_become_the_end_of_their_epoch():
    checkpoint = {"epoch": NJORD_EPOCH,
                  "loops": {"fit_loop": copy.deepcopy(NJORD_FIT_LOOP)}}
    progress = checkpoint["loops"]["fit_loop"]["epoch_progress"]
    assert lightning_restarts(progress) and not restart_stage_found(progress)
    assert "end of epoch 689" in repair_epoch_progress(checkpoint)
    end = {"ready": 690, "started": 690, "processed": 690, "completed": 689}
    assert progress == {"total": end, "current": end}
    assert not lightning_restarts(progress) and restart_stage_found(progress)
    assert repair_epoch_progress(checkpoint) is None  # idempotent


@pytest.mark.parametrize(
    "checkpoint",
    [{}, {"epoch": 3}, {"epoch": 3, "loops": {}},
     {"epoch": None, "loops": {"fit_loop": copy.deepcopy(NJORD_FIT_LOOP)}},
     {"epoch": 3, "loops": {"fit_loop": {"epoch_progress": {"total": {}}}}}],
)
def test_checkpoints_without_counters_are_left_alone(checkpoint):
    before = copy.deepcopy(checkpoint)
    assert repair_epoch_progress(checkpoint) is None
    assert checkpoint == before


# ------------------------------------------------------- the chain in Lightning
class SaveAtEpochEnd(pl.Callback):
    """Writes where ``LastCheckpoint`` writes last.ckpt."""

    def __init__(self, path):
        self.path = str(path)

    def on_train_epoch_end(self, trainer, pl_module):
        trainer.save_checkpoint(self.path)


class Tiny(pl.LightningModule):
    def __init__(self, repair):
        super().__init__()
        torch.manual_seed(0)
        self.layer = torch.nn.Linear(3, 1)
        self.repair = repair
        self.updates = {}

    def on_load_checkpoint(self, checkpoint):
        if self.repair:  # as ARModel.on_load_checkpoint
            repair_epoch_progress(checkpoint)

    def training_step(self, batch, batch_idx):
        epoch = self.current_epoch
        self.updates[epoch] = self.updates.get(epoch, 0) + 1
        return self.layer(batch[0]).pow(2).mean()

    def validation_step(self, batch, batch_idx):
        self.log("val", self.layer(batch[0]).mean())

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters())


def _fit(repair, max_epochs, save, resume=None):
    data = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.randn(16, 3)), batch_size=2
    )
    model = Tiny(repair)
    trainer = pl.Trainer(
        max_epochs=max_epochs, limit_train_batches=2, limit_val_batches=2,
        accelerator="cpu", devices=1, logger=False,
        enable_progress_bar=False, enable_model_summary=False,
        enable_checkpointing=False, num_sanity_val_steps=0,
        callbacks=[SaveAtEpochEnd(save)],
    )
    trainer.fit(model, data, data, ckpt_path=None if resume is None
                else str(resume))
    return model.updates, trainer.global_step


def _start(directory):
    """A checkpoint of Tiny with the loop state of njord.ckpt."""
    seed = Path(directory) / "seed.ckpt"
    _fit(False, 1, seed)
    checkpoint = torch.load(seed, weights_only=False)
    checkpoint["loops"]["fit_loop"] = copy.deepcopy(NJORD_FIT_LOOP)
    checkpoint["epoch"], checkpoint["global_step"] = NJORD_EPOCH, NJORD_STEP
    start = Path(directory) / "start.ckpt"
    torch.save(checkpoint, start)
    return start


def test_without_repair_the_first_epoch_of_a_resume_is_empty():
    """Control: the test reproduces F-059 with this Lightning version
    (Piora, jobs 103982 and 103986: the same updates and steps)."""
    with tempfile.TemporaryDirectory() as directory:
        start, last = _start(directory), Path(directory) / "last.ckpt"
        assert _fit(False, 692, last, start) == ({690: 2, 691: 2}, 68850)
        assert _fit(False, 693, Path(directory) / "b.ckpt", last) == (
            {}, 68850)


def test_with_repair_every_epoch_trains():
    with tempfile.TemporaryDirectory() as directory:
        start, last = _start(directory), Path(directory) / "last.ckpt"
        # njord.ckpt counts as the end of epoch 689
        assert _fit(True, 692, last, start) == ({690: 2, 691: 2}, 68850)
        assert _fit(True, 693, Path(directory) / "b.ckpt", last) == (
            {692: 2}, 68852)
        assert _fit(True, 694, Path(directory) / "c.ckpt", last) == (
            {692: 2, 693: 2}, 68854)
        # A checkpoint of a consistent run is not changed
        checkpoint = torch.load(Path(directory) / "c.ckpt",
                                weights_only=False)
        assert repair_epoch_progress(checkpoint) is None


# ------------------------------------------------------ the training command
def test_ar_model_repairs_before_lightning_restores_the_loops():
    from neural_lam.models.ar_model import ARModel

    model = SimpleNamespace(
        restore_opt=True,
        args=SimpleNamespace(optimizer="adamw"),
        _check_optimizer_matches=ARModel._check_optimizer_matches,
        _fix_legacy_muon_lr=lambda checkpoint: None,
    )
    checkpoint = {"epoch": NJORD_EPOCH, "state_dict": {},
                  "optimizer_name": "adamw",
                  "loops": {"fit_loop": copy.deepcopy(NJORD_FIT_LOOP)}}
    ARModel.on_load_checkpoint(model, checkpoint)
    progress = checkpoint["loops"]["fit_loop"]["epoch_progress"]
    assert progress["current"] == {"ready": 690, "started": 690,
                                   "processed": 690, "completed": 689}
