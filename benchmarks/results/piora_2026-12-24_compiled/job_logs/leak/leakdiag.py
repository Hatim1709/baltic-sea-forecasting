"""train_model with one thing changed: python leakdiag.py CASE[+CASE] <train_model arguments>"""
import functools, gc, sys
import torch
import pytorch_lightning as pl
import neural_lam.train_model as tm
def run():
    cases = sys.argv.pop(1).split("+")
    if "noddp" in cases:
        init = pl.Trainer.__init__
        @functools.wraps(init)
        def patched(self, *a, **k):
            k["strategy"] = "auto"; k["devices"] = 1; k.pop("use_distributed_sampler", None)
            return init(self, *a, **k)
        pl.Trainer.__init__ = patched
    if "gc" in cases:
        old = tm.StepMeasurements.on_train_batch_start
        def start(self, *a, **k):
            gc.collect(); return old(self, *a, **k)
        tm.StepMeasurements.on_train_batch_start = start
    if "aot" in cases:
        tm.compile_layers = functools.partial(tm.compile_layers, backend="aot_eager")
    if "nostop" in cases:
        import torch.utils.checkpoint as c
        c._enable_checkpoint_early_stop = False
        orig = c._checkpoint_without_reentrant_generator
    sys.argv[0] = "train_model"
    tm.main()


if __name__ == "__main__":  # data loader workers import this file again
    run()
