"""
How much arithmetic and memory traffic does one training update contain?

This gives the two numbers a roofline plot needs for the real model:

  work      matrix-multiply FLOPs (exact, 2*M*N*K per matmul) and the number
            of elements the other operations produce
  traffic   bytes moved, estimated per operation as "every input is read and
            every output is written once" (no cache reuse between
            operations). Gathers and scatters, which touch only the rows
            they need, use their own, smaller estimate.

operational intensity = matmul FLOPs / bytes. Together with the measured peak
bandwidth and compute of the same GPU (roofline_probe.py) it places the
forward pass on the roofline and bounds how much faster any implementation
of it could be (course rule: performance bounds, Hoefler & Belli rule 11).

What the numbers are, honestly
------------------------------
* FLOPs of matmuls are exact for the operations PyTorch dispatches. Custom
  kernels that bypass PyTorch's dispatcher (for example a fused kernel from a
  compiler) are not seen. Run this on the EAGER model, not --compile_layers.
* Bytes are an ESTIMATE of traffic if nothing stayed in cache between
  operations. Real DRAM traffic is not larger for dense operations (cache
  hits only remove traffic) but can be larger for random gathers (partly used
  cache lines). So the operational intensity here is a lower-bound-style
  figure for dense work. The report keeps the plain "inputs + outputs" sum
  (`bytes_naive`) next to the gather/scatter-aware one (`bytes_model`).
* The update is split into forward (through the loss), backward and
  optimizer, using the same Lightning hooks as the step profiler.
* Times are measured on separate updates, WITHOUT the counting hooks (the
  counter slows Python down), by synchronizing at the phase boundaries.

Usage (inside the GPU allocation, from the folder with sample_data/):
  python benchmarks/forward_work.py --selftest          # 5 s, CPU is fine
  python benchmarks/forward_work.py --workdir . --output_dir work_runs \
      --width 1024 --steps 1 --policy off
Writes <output_dir>/forward_work.json and forward_work.txt.
"""

# Standard library
import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

try:  # the classification below is plain Python and testable without torch
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
except ImportError:  # pragma: no cover - exercised in the CPU-only sandbox
    torch = None
    TorchDispatchMode = object

CATEGORIES = (
    "matmul",
    "gather",
    "scatter",
    "copy_cast",
    "norm",
    "cat",
    "reduction",
    "elementwise",
    "other",
)

MATMUL_OPS = ("mm", "addmm", "bmm", "baddbmm")
GATHER_OPS = ("index", "index_select", "gather", "embedding")
SCATTER_OPS = (
    "index_add",
    "index_add_",
    "scatter_add",
    "scatter_add_",
    "scatter",
    "scatter_",
    "scatter_reduce",
    "scatter_reduce_",
    "index_put",
    "index_put_",
    "_index_put_impl_",
    "index_copy",
    "index_copy_",
)
COPY_OPS = ("_to_copy", "copy_", "clone", "contiguous", "_copy_from")
NORM_PREFIXES = ("native_layer_norm", "layer_norm", "native_batch_norm")
REDUCTION_OPS = ("sum", "mean", "var", "var_mean", "std", "amax", "amin", "max")
ELEMENTWISE_HINTS = (
    "add",
    "sub",
    "mul",
    "div",
    "neg",
    "silu",
    "sigmoid",
    "relu",
    "gelu",
    "tanh",
    "exp",
    "log",
    "pow",
    "sqrt",
    "rsqrt",
    "where",
    "clamp",
    "masked_fill",
    "fill",
    "zero",
    "_foreach",
    "_fused",
    "lerp",
    "abs",
    "sign",
    "mse",
    "threshold",
    "dropout",
    "maximum",
    "minimum",
)


# Comparison operations are matched by exact name: as substrings, two-letter
# hints would match unrelated names ("ne" in "something_new").
COMPARISON_OPS = ("eq", "ne", "lt", "gt", "le", "ge")


def op_short_name(qualified):
    """'aten.addmm.default' -> 'addmm'; 'aten.add_.Tensor' -> 'add_'"""
    parts = str(qualified).split(".")
    return parts[1] if len(parts) > 1 else parts[0]


def categorize(qualified):
    """Category of an operation, from its qualified name"""
    name = op_short_name(qualified)
    if name in MATMUL_OPS:
        return "matmul"
    if name in GATHER_OPS:
        return "gather"
    if name in SCATTER_OPS:
        return "scatter"
    if name in COPY_OPS:
        return "copy_cast"
    if name.startswith(NORM_PREFIXES):
        return "norm"
    if name in ("cat", "stack", "_cat"):
        return "cat"
    if name in REDUCTION_OPS or name.startswith(
        tuple(op + "_" for op in ("sum", "mean"))
    ):
        return "reduction"
    if name.rstrip("_") in COMPARISON_OPS:
        return "elementwise"
    if any(hint in name for hint in ELEMENTWISE_HINTS):
        return "elementwise"
    return "other"


def matmul_flops(name, shapes):
    """
    FLOPs (multiply and add counted separately) of one matmul-family call.
    `shapes` are the shapes of the tensor operands in call order:
      mm(a[M,K], b[K,N])            -> 2*M*K*N
      addmm(bias, a[M,K], b[K,N])   -> 2*M*K*N   (bias add is lower order)
      bmm(a[B,M,K], b[B,K,N])       -> 2*B*M*K*N
      baddbmm(bias, a, b)           -> as bmm
    """
    if name in ("mm", "addmm"):
        a, b = shapes[-2], shapes[-1]
        return 2 * a[0] * a[1] * b[1]
    if name in ("bmm", "baddbmm"):
        a, b = shapes[-2], shapes[-1]
        return 2 * a[0] * a[1] * a[2] * b[2]
    return 0


def fresh_tally():
    return {
        category: {
            "calls": 0,
            "flops": 0,
            "elements_out": 0,
            "bytes_naive": 0,
            "bytes_model": 0,
        }
        for category in CATEGORIES
    }


def add_totals(tally):
    """Sum a tally over its categories"""
    totals = {
        key: sum(row[key] for row in tally.values())
        for key in ("calls", "flops", "elements_out", "bytes_naive", "bytes_model")
    }
    bytes_model = totals["bytes_model"]
    totals["intensity_flop_per_byte_model"] = (
        totals["flops"] / bytes_model if bytes_model else None
    )
    naive = totals["bytes_naive"]
    totals["intensity_flop_per_byte_naive"] = (
        totals["flops"] / naive if naive else None
    )
    return totals


class WorkMode(TorchDispatchMode):  # type: ignore[misc,valid-type]
    """
    Dispatch mode that tallies FLOPs and bytes of every operation per phase.
    Use as a context manager; set `phase` between phases.
    """

    def __init__(self):
        super().__init__()
        self.phase = "forward"
        self.tallies = defaultdict(fresh_tally)
        self.unclassified = defaultdict(int)

    @staticmethod
    def _tensors(obj):
        if torch.is_tensor(obj):
            yield obj
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                yield from WorkMode._tensors(item)
        elif isinstance(obj, dict):
            for item in obj.values():
                yield from WorkMode._tensors(item)

    @staticmethod
    def _is_pure_view(func):
        """A view (reshape, transpose, slice...) moves no data"""
        returns = func._schema.returns
        return bool(returns) and all(
            r.alias_info is not None and not r.alias_info.is_write
            for r in returns
        )

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        if self._is_pure_view(func):
            return out
        qualified = str(func)
        category = categorize(qualified)
        name = op_short_name(qualified)
        ins = list(self._tensors(args)) + list(self._tensors(kwargs))
        outs = list(self._tensors(out))
        nbytes = lambda ts: sum(t.numel() * t.element_size() for t in ts)  # noqa: E731
        naive = nbytes(ins) + nbytes(outs)
        model = naive
        if category == "gather" and outs:
            # rows read = rows written; plus the index tensor
            index = [t for t in ins if not t.is_floating_point()]
            model = 2 * nbytes(outs[:1]) + nbytes(index)
        elif category == "scatter":
            index = [t for t in ins if not t.is_floating_point()]
            values = [t for t in ins if t.is_floating_point()]
            # read values, read+write the touched destination rows, read index
            src = values[-1:] if values else []
            model = 3 * nbytes(src) + nbytes(index)
        row = self.tallies[self.phase][category]
        row["calls"] += 1
        row["bytes_naive"] += naive
        row["bytes_model"] += model
        row["elements_out"] += sum(t.numel() for t in outs)
        if category == "matmul":
            shapes = [tuple(t.shape) for t in ins]
            row["flops"] += matmul_flops(name, shapes)
        if category == "other":
            self.unclassified[qualified] += 1
        return out


def summarize_phases(tallies):
    """JSON-able per-phase tallies with totals and a whole-update total"""
    result = {}
    whole = fresh_tally()
    for phase, tally in tallies.items():
        result[phase] = {
            "by_category": tally,
            "total": add_totals(tally),
        }
        for category, row in tally.items():
            for key, value in row.items():
                whole[category][key] += value
    result["update"] = {"by_category": whole, "total": add_totals(whole)}
    return result


# ------------------------------------------------------------------ selftest


def selftest():
    """
    Check the counter on a tiny model whose work is known exactly. Returns
    a list of problems (empty = fine). Runs on CPU in a few seconds.
    """
    if torch is None:
        return ["torch is not installed"]
    problems = []
    batch, d_in, d_out = 128, 64, 32
    layer = torch.nn.Linear(d_in, d_out)
    x = torch.randn(batch, d_in, requires_grad=True)
    table = torch.randn(1000, 16)
    idx = torch.randint(0, 1000, (500,))
    dest = torch.zeros(1000, 16)
    with WorkMode() as mode:
        mode.phase = "forward"
        y = layer(x)
        gathered = table[idx]  # aten.index
        _ = dest.index_add(0, idx, gathered)
        loss = y.pow(2).sum()
        mode.phase = "backward"
        loss.backward()
    summary = summarize_phases(mode.tallies)
    forward = summary["forward"]["by_category"]
    backward = summary["backward"]["by_category"]
    expected_forward = 2 * batch * d_in * d_out
    if forward["matmul"]["flops"] != expected_forward:
        problems.append(
            f"forward matmul FLOPs {forward['matmul']['flops']} != "
            f"{expected_forward}"
        )
    # backward of Linear: grad_input (x requires grad) and grad_weight
    expected_backward = 2 * expected_forward
    if backward["matmul"]["flops"] != expected_backward:
        problems.append(
            f"backward matmul FLOPs {backward['matmul']['flops']} != "
            f"{expected_backward}"
        )
    row_bytes = 16 * 4
    gather = forward["gather"]
    if gather["bytes_model"] != 2 * 500 * row_bytes + 500 * 8:
        problems.append(f"gather bytes {gather['bytes_model']} unexpected")
    if forward["scatter"]["calls"] < 1:
        problems.append("index_add was not classified as scatter")
    if forward["gather"]["calls"] < 1:
        problems.append("table[idx] was not classified as gather")
    # a view must not add traffic. Only true views here: x.t().reshape(-1)
    # would copy, because a transposed matrix is not contiguous, and that
    # copy is real traffic.
    with WorkMode() as mode:
        _ = x.t()
        _ = x.view(-1)
        _ = x[:10]
    views = sum(
        row["bytes_naive"]
        for tally in mode.tallies.values()
        for category, row in tally.items()
        if category != "copy_cast"
    )
    if views:
        problems.append("a transpose/reshape view was counted as traffic")
    return problems


# --------------------------------------------------------------- real model


def make_callback(out_dir, count_batch, timed_batches):
    """
    Lightning callback: counts work in update `count_batch`, and measures
    phase times in each update of `timed_batches` (no counting hooks active).
    """
    import pytorch_lightning as pl  # local: not needed for the selftest

    class WorkProfiler(pl.Callback):
        def __init__(self, *_args, **_kwargs):
            self.mode = None
            self.timed = []
            self.mark = None

        @staticmethod
        def _sync():
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        def on_train_batch_start(self, trainer, model, batch, batch_idx):
            if batch_idx == count_batch:
                self.mode = WorkMode()
                self.mode.__enter__()
            elif batch_idx in timed_batches:
                self._sync()
                self.mark = [time.perf_counter()]

        def on_before_backward(self, trainer, model, loss):
            if self.mode is not None:
                self.mode.phase = "backward"
            elif self.mark is not None:
                self._sync()
                self.mark.append(time.perf_counter())

        def on_after_backward(self, trainer, model):
            if self.mode is not None:
                self.mode.phase = "optimizer"
            elif self.mark is not None:
                self._sync()
                self.mark.append(time.perf_counter())

        def on_train_batch_end(
            self, trainer, model, outputs, batch, batch_idx
        ):
            if self.mode is not None and batch_idx == count_batch:
                self.mode.__exit__(None, None, None)
                summary = summarize_phases(self.mode.tallies)
                args = getattr(model, "args", None)
                result = {
                    "meta": {
                        "torch": torch.__version__,
                        "device": (
                            torch.cuda.get_device_name()
                            if torch.cuda.is_available()
                            else "cpu"
                        ),
                        "policy": getattr(model, "ckpt_policy", None),
                        "ar_steps_train": getattr(args, "ar_steps_train", None),
                        "hidden_dim": getattr(args, "hidden_dim", None),
                        "counted_update": count_batch,
                        "timed_updates": sorted(timed_batches),
                        "compile_layers": bool(
                            getattr(args, "compile_layers", False)
                        ),
                    },
                    "work": summary,
                    "unclassified_ops": dict(self.mode.unclassified),
                    "phase_ms": [],
                }
                self.result = result
                self.mode = None
            elif self.mark is not None:
                self._sync()
                self.mark.append(time.perf_counter())
                # marks: start, before backward, after backward, end
                if len(self.mark) == 4:
                    ms = [
                        1000 * (self.mark[i + 1] - self.mark[i])
                        for i in range(3)
                    ]
                    self.timed.append(
                        {
                            "update": batch_idx,
                            "forward": ms[0],
                            "backward": ms[1],
                            "optimizer": ms[2],
                        }
                    )
                self.mark = None
            done = getattr(self, "result", None)
            if done is not None and len(self.timed) == len(timed_batches):
                done["phase_ms"] = self.timed
                for phase in ("forward", "backward", "optimizer"):
                    values = [row[phase] for row in self.timed]
                    done["meta"][f"{phase}_ms_mean"] = statistics.mean(values)
                out = Path(out_dir)
                out.mkdir(parents=True, exist_ok=True)
                (out / "forward_work.json").write_text(
                    json.dumps(done, indent=1)
                )
                (out / "forward_work.txt").write_text(report_text(done))
                print(f"Work counts written to {out}", flush=True)

    return WorkProfiler


def report_text(result):
    """Plain-text table of one counting run"""
    lines = []
    meta = result["meta"]
    lines.append(
        f"policy={meta['policy']} steps={meta['ar_steps_train']} "
        f"width={meta['hidden_dim']} device={meta['device']} "
        f"torch={meta['torch']}"
    )
    for phase in ("forward", "backward", "optimizer", "update"):
        if phase not in result["work"]:
            continue
        total = result["work"][phase]["total"]
        ms = meta.get(f"{phase}_ms_mean")
        lines.append(
            f"\n[{phase}]  matmul GFLOP {total['flops'] / 1e9:.1f}   "
            f"traffic GiB (model) {total['bytes_model'] / 2**30:.2f}   "
            f"(naive) {total['bytes_naive'] / 2**30:.2f}   "
            f"intensity {total['intensity_flop_per_byte_model'] or 0:.1f} "
            f"FLOP/byte   "
            + (f"time {ms:.1f} ms" if ms else "")
        )
        lines.append(f"  {'category':<12}{'calls':>8}{'GFLOP':>10}"
                     f"{'GiB model':>11}{'GiB naive':>11}")
        for category, row in result["work"][phase]["by_category"].items():
            if not row["calls"]:
                continue
            lines.append(
                f"  {category:<12}{row['calls']:>8}"
                f"{row['flops'] / 1e9:>10.1f}"
                f"{row['bytes_model'] / 2**30:>11.2f}"
                f"{row['bytes_naive'] / 2**30:>11.2f}"
            )
    if result["unclassified_ops"]:
        top = sorted(result["unclassified_ops"].items(), key=lambda kv: -kv[1])
        lines.append("\nunclassified operations (category 'other'): "
                     + ", ".join(f"{k} x{v}" for k, v in top[:10]))
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--workdir", default=".")
    parser.add_argument("--output_dir", default="work_runs")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--policy", default="off")
    parser.add_argument(
        "--count_update", type=int, default=3,
        help="0-based update whose operations are counted (after warmup)",
    )
    parser.add_argument(
        "--timed_updates", type=int, default=5,
        help="updates after the counted one that are timed without hooks",
    )
    args = parser.parse_args(argv)
    if args.selftest:
        problems = selftest()
        for problem in problems:
            print("SELFTEST PROBLEM:", problem)
        print("forward_work selftest:", "FAILED" if problems else "ok")
        return 1 if problems else 0
    if torch is None:
        raise SystemExit("torch is required")

    import os

    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    sys.path.insert(0, str(here.parent))
    import run_ckpt_policy_benchmark as bench  # noqa: E402

    out = Path(args.output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    timed = set(
        range(args.count_update + 1, args.count_update + 1 + args.timed_updates)
    )
    total = args.count_update + 1 + args.timed_updates
    train_args = bench.training_args(
        args.width, args.steps, args.policy, 0, ""
    )
    # run exactly `total` updates: 1 epoch of `total` batches
    for flag, value in (("--epochs", "1"), ("--limit_train_batches", str(total))):
        train_args[train_args.index(flag) + 1] = value
    train_args += ["--profile_dir", str(out), "--profile_batch", "1000000"]
    os.chdir(args.workdir)
    from neural_lam import train_model  # noqa: E402

    train_model.StepProfiler = make_callback(out, args.count_update, timed)
    train_model.main(train_args)
    if not (out / "forward_work.json").exists():
        raise SystemExit(
            "no forward_work.json written: training failed or the run was "
            "too short (see the log above)"
        )
    print((out / "forward_work.txt").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
