"""
Memory after every operation of ONE training update (--trace_op_memory).

For each operation PyTorch executes during forward, backward (including the
recomputation of checkpointed blocks) the tracer stores the GPU memory that
is allocated by tensors right after it, so that a plot of "memory against
operation number" shows where the peak is and how a checkpointing policy
trades stored memory for recomputation. The result is
``<out_dir>/op_memory.json``, drawn by benchmarks/op_memory_plot.py.

It is a separate tool from the benchmark measurements: nothing in the Pareto
study uses it, and it is only active when asked for. It never changes
results; the hook only reads a counter. It slows the update down, so its
timings must not be used.

How it works: a TorchDispatchMode sees every operation, also those that the
autograd engine runs in backward. Backward is recognised by a running
autograd graph task (``torch._C._current_graph_task_id() != -1``), so the
forward operations that a checkpoint recomputes inside backward count as
"backward" phase, as in the plot of the Jane Street article.

Limits
* Memory is read after an operation, so a short-lived workspace inside one
  operation is not seen; ``peak_true_mib`` (the allocator's own maximum) is
  stored next to ``peak_sampled_mib`` to show the difference.
* Memory that is freed by Python between operations appears at the next one.
* GPU only (memory_allocated needs CUDA).
"""

# Standard library
import json
from pathlib import Path

# Third-party
import pytorch_lightning as pl
import torch
from torch.utils._python_dispatch import TorchDispatchMode

MIB = 2**20


class OpMemoryMode(TorchDispatchMode):
    """
    Records ``torch.cuda.memory_allocated()`` after every operation.

    allocated   bytes after each operation
    op_ids      index into ``names`` for each operation
    names       operation names (each stored once)
    backward_start  index of the first operation run by the autograd engine
                    (None if backward was not seen)
    """

    def __init__(self, memory_fn=None, backward_fn=None):
        super().__init__()
        self.memory_fn = memory_fn or torch.cuda.memory_allocated
        self.backward_fn = backward_fn or _in_backward
        self.allocated = []
        self.op_ids = []
        self.names = []
        self._ids = {}
        self.backward_start = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        name = str(func)
        op_id = self._ids.get(name)
        if op_id is None:
            op_id = self._ids[name] = len(self.names)
            self.names.append(name)
        if self.backward_start is None and self.backward_fn():
            self.backward_start = len(self.allocated)
        self.allocated.append(int(self.memory_fn()))
        self.op_ids.append(op_id)
        return result


def _in_backward():
    """True while the autograd engine runs a backward pass"""
    return torch._C._current_graph_task_id() != -1


class OpMemoryTracer(pl.Callback):
    """
    Trace the training update number `batch_idx` (0-based; choose >= 2 so that
    the optimizer state exists) from the start of its forward pass to the end
    of its backward pass and write ``<out_dir>/op_memory.json``.
    """

    def __init__(self, out_dir, batch_idx=3):
        self.out_dir = Path(out_dir)
        self.batch_idx = batch_idx
        self.mode = None

    def on_train_batch_start(self, trainer, model, batch, batch_idx):
        if batch_idx != self.batch_idx:
            return
        if not any(p.is_cuda for p in model.parameters()):
            raise RuntimeError("--trace_op_memory needs a GPU run")
        torch.cuda.synchronize()
        self.baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        self.mode = OpMemoryMode()
        self.mode.__enter__()

    def _stop(self):
        mode, self.mode = self.mode, None
        if mode is not None:
            mode.__exit__(None, None, None)
        return mode

    def on_exception(self, trainer, model, exception):
        self._stop()

    def on_after_backward(self, trainer, model):
        if self.mode is None:
            return
        torch.cuda.synchronize()
        peak_true = torch.cuda.max_memory_allocated()
        mode = self._stop()
        args = getattr(model, "args", None)
        peak_sampled = max(mode.allocated) if mode.allocated else 0
        result = {
            "meta": {
                "torch": torch.__version__,
                "device": torch.cuda.get_device_name(),
                "policy": getattr(model, "ckpt_policy", None),
                "ckpt_unroll_steps": getattr(model, "ckpt_unroll_steps", -1),
                "ar_steps_train": getattr(args, "ar_steps_train", None),
                "hidden_dim": getattr(args, "hidden_dim", None),
                "batch_idx": self.batch_idx,
                "operations": len(mode.allocated),
                "peak_sampled_mib": peak_sampled / MIB,
                "peak_true_mib": peak_true / MIB,
            },
            "baseline_bytes": self.baseline,
            "backward_start": mode.backward_start,
            "op_names": mode.names,
            "op_ids": mode.op_ids,
            "allocated_bytes": mode.allocated,
        }
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / "op_memory.json"
        path.write_text(json.dumps(result))
        note = ""
        if mode.backward_start is None:
            note = " WARNING: no backward operation was seen"
        print(
            f"Operation memory trace written to {path} "
            f"({len(mode.allocated)} operations){note}",
            flush=True,
        )
