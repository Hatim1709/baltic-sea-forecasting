"""
Measured ceilings of ONE GPU, for the roofline of the training step.

The roofline model (DPHPC lecture 8) bounds the speed of a kernel by
        min( peak compute , operational intensity x peak bandwidth ).
The course asks for EMPIRICAL peaks, not datasheet values (Hoefler & Belli,
rule 11), so this script measures them on the GPU that runs the study:

  bandwidth (GB/s)   copy and add of large arrays (the usual streaming
                     ceiling), plus gather and scatter-add of rows at the
                     shape of Njord's message passing: the forward pass is
                     bound by these, not by streaming
  compute (TFLOP/s)  large bf16 matmul (the model's precision), TF32, fp32,
                     and a "skinny" bf16 matmul with the shapes of the MLPs
                     (millions of rows x width 1024)

Method. All buffers are allocated once. Every kernel is warmed up, then timed
in `--blocks` blocks of `--iters` back-to-back calls with CUDA events. The
blocks of the different kernels are INTERLEAVED in a random order (round r
runs one block of every kernel), so clock or thermal drift hits all kernels
alike instead of favouring the last ones. Each block gives one rate.

One launch of this script is one fresh process. Run it several times (the
Slurm script runs 5) and take the launch as the unit of repetition, like
every other measurement of the study; pareto_collect.py pools them and gives
a 95 % bootstrap interval over launches. The "ceiling" of a kernel is the
median rate; the best block is kept as well because a roofline is an upper
envelope. State which one a figure uses.

  python benchmarks/roofline_probe.py --selftest        # seconds, CPU is fine
  python benchmarks/roofline_probe.py --output roofline_1.json
Use --scale 0.25 on GPUs with less than 24 GB (it shrinks the buffers).
"""

# Standard library
import argparse
import json
import random
import statistics
import subprocess
import sys
import time

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

GIB = 2**30


def smi(query):
    """One nvidia-smi query as a dict, or {} when unavailable"""
    fields = [
        "name",
        "clocks.sm",
        "clocks.max.sm",
        "clocks.mem",
        "clocks.max.mem",
        "power.draw",
        "power.limit",
        "temperature.gpu",
        "clocks_throttle_reasons.active",
    ]
    try:
        done = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, check=False,
        )
        values = [v.strip() for v in done.stdout.strip().split(",")]
        return dict(zip(fields, values)) if len(values) == len(fields) else {}
    except (OSError, subprocess.TimeoutExpired):
        return {}


def plan_sizes(scale):
    """Sizes of the buffers (elements/rows), shrunk by `scale`"""
    return {
        "stream_elems": max(int(2**28 * scale), 2**12),  # 1 GiB of fp32
        "table_rows": max(int(2_000_000 * scale), 64),
        "index_rows": max(int(4_000_000 * scale), 64),
        "row_width": 256,  # bf16 elements per row = 512 bytes
        "matmul_square": max(int(8192 * scale**0.5) // 64 * 64, 64),
        "skinny_rows": max(int(3_000_000 * scale), 64),
        "skinny_width": 1024,
    }


def buffer_bytes(sizes):
    """Rough device memory needed by all buffers"""
    stream = 4 * sizes["stream_elems"] * 5  # fp32: copy 2, add 3 (shared)
    stream += 2 * sizes["stream_elems"] * 3  # bf16 add
    row = sizes["row_width"] * 2
    gather = sizes["table_rows"] * row + sizes["index_rows"] * row
    # bf16 and fp32 copies of destination rows and source rows (1 + 2 each)
    scatter = (sizes["table_rows"] + sizes["index_rows"]) * row * 3
    n = sizes["matmul_square"]
    square = 3 * n * n * 2 + 3 * n * n * 4
    skinny = sizes["skinny_rows"] * sizes["skinny_width"] * 2 * 2
    return stream + gather + scatter + square + skinny + sizes["index_rows"] * 8


def build_cases(sizes, device, seed=0):
    """
    List of cases: {name, kind: 'bandwidth'|'compute', amount, run}.
    `amount` is bytes (GB/s = amount / s / 1e9) or FLOPs per call.
    Traffic uses the same rule as forward_work.py: copy/add read inputs and
    write the output; a gather reads and writes the selected rows plus the
    indices; a scatter-add reads the source and indices and reads+writes the
    destination rows.
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    cases = []
    n = sizes["stream_elems"]
    f32 = lambda *shape: torch.randn(*shape, device=device)  # noqa: E731
    a, b, c = f32(n), f32(n), torch.empty(n, device=device)
    cases.append(("copy_fp32", "bandwidth", 2 * 4 * n,
                  lambda: c.copy_(a)))
    cases.append(("add_fp32", "bandwidth", 3 * 4 * n,
                  lambda: torch.add(a, b, out=c)))
    ab, bb = a.bfloat16(), b.bfloat16()
    cb = torch.empty_like(ab)
    cases.append(("add_bf16", "bandwidth", 3 * 2 * n,
                  lambda: torch.add(ab, bb, out=cb)))

    rows, e, w = sizes["table_rows"], sizes["index_rows"], sizes["row_width"]
    table = torch.randn(rows, w, device=device).bfloat16()
    index = torch.randint(0, rows, (e,), device=device, generator=gen)
    gathered_bytes = e * w * 2
    cases.append(("gather_bf16", "bandwidth",
                  2 * gathered_bytes + e * 8,
                  lambda: torch.index_select(table, 0, index)))
    src = torch.randn(e, w, device=device).bfloat16()
    dest = torch.zeros(rows, w, device=device).bfloat16()
    cases.append(("scatter_add_bf16", "bandwidth",
                  3 * gathered_bytes + e * 8,
                  lambda: dest.index_add_(0, index, src)))
    src32, dest32 = src.float(), dest.float()
    cases.append(("scatter_add_fp32", "bandwidth",
                  3 * e * w * 4 + e * 8,
                  lambda: dest32.index_add_(0, index, src32)))

    m = sizes["matmul_square"]
    x = torch.randn(m, m, device=device)
    y = torch.randn(m, m, device=device)
    xb, yb = x.bfloat16(), y.bfloat16()
    flops = 2 * m**3

    def with_tf32(enabled, fn):
        def run():
            previous = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = enabled
            try:
                return fn()
            finally:
                torch.backends.cuda.matmul.allow_tf32 = previous
        return run

    cases.append(("matmul_bf16", "compute", flops, lambda: xb @ yb))
    cases.append(("matmul_tf32", "compute", flops,
                  with_tf32(True, lambda: x @ y)))
    cases.append(("matmul_fp32", "compute", flops,
                  with_tf32(False, lambda: x @ y)))
    sk, sw = sizes["skinny_rows"], sizes["skinny_width"]
    tall = torch.randn(sk, sw, device=device).bfloat16()
    weight = torch.randn(sw, sw, device=device).bfloat16()
    cases.append(("matmul_bf16_mlp_shape", "compute", 2 * sk * sw * sw,
                  lambda: tall @ weight))
    return [dict(name=n_, kind=k, amount=a_, run=r) for n_, k, a_, r in cases]


def run_probe(cases, device, blocks, iters, warmup, seed):
    """Interleaved timing. Returns {name: [seconds per call, ...]}"""
    cuda = device == "cuda"

    def sync():
        if cuda:
            torch.cuda.synchronize()

    for case in cases:
        for _ in range(warmup):
            case["run"]()
    sync()
    samples = {case["name"]: [] for case in cases}
    rng = random.Random(seed)
    for _ in range(blocks):
        order = list(cases)
        rng.shuffle(order)
        for case in order:
            if cuda:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(iters):
                    case["run"]()
                end.record()
                end.synchronize()
                seconds = start.elapsed_time(end) / 1000 / iters
            else:
                began = time.perf_counter()
                for _ in range(iters):
                    case["run"]()
                seconds = (time.perf_counter() - began) / iters
            samples[case["name"]].append(seconds)
    return samples


def summarize(cases, samples):
    """Per-case rates (GB/s or TFLOP/s) from the timing samples"""
    out = {}
    for case in cases:
        unit = 1e9 if case["kind"] == "bandwidth" else 1e12
        rates = [case["amount"] / s / unit for s in samples[case["name"]]]
        out[case["name"]] = {
            "kind": case["kind"],
            "unit": "GB/s" if case["kind"] == "bandwidth" else "TFLOP/s",
            "amount_per_call": case["amount"],
            "seconds_per_call": samples[case["name"]],
            "rates": rates,
            "median_rate": statistics.median(rates),
            "best_rate": max(rates),
        }
    return out


def text_report(result):
    lines = [f"device: {result['device']}   scale={result['scale']}   "
             f"blocks={result['blocks']} x {result['iters']} calls"]
    for name, row in result["kernels"].items():
        lines.append(
            f"  {name:<24}{row['median_rate']:>10.1f} {row['unit']:<8} "
            f"(best {row['best_rate']:.1f}, "
            f"min {min(row['rates']):.1f})"
        )
    return "\n".join(lines)


def probe(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.require_gpu and device != "cuda":
        raise SystemExit("no GPU visible (--require_gpu)")
    scale = args.scale
    if device == "cuda":
        free = torch.cuda.mem_get_info()[0]
        while buffer_bytes(plan_sizes(scale)) > 0.7 * free and scale > 0.01:
            scale *= 0.8
        if scale != args.scale:
            print(f"scale reduced {args.scale} -> {scale:.3f} to fit memory")
    sizes = plan_sizes(scale)
    before = smi("before")
    cases = build_cases(sizes, device, args.seed)
    samples = run_probe(
        cases, device, args.blocks, args.iters, args.warmup, args.seed
    )
    after = smi("after")
    result = {
        "device": (torch.cuda.get_device_name() if device == "cuda"
                   else "cpu"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "scale": scale,
        "sizes": sizes,
        "blocks": args.blocks,
        "iters": args.iters,
        "warmup": args.warmup,
        "seed": args.seed,
        "nvidia_smi_before": before,
        "nvidia_smi_after": after,
        "kernels": summarize(cases, samples),
    }
    return result


def selftest():
    """Tiny CPU run: structure and plausibility. Returns problems."""
    if torch is None:
        return ["torch is not installed"]
    args = argparse.Namespace(
        scale=0.0005, blocks=3, iters=2, warmup=1, seed=1, require_gpu=False
    )
    result = probe(args)
    problems = []
    expected = {
        "copy_fp32", "add_fp32", "add_bf16", "gather_bf16",
        "scatter_add_bf16", "scatter_add_fp32", "matmul_bf16",
        "matmul_tf32", "matmul_fp32", "matmul_bf16_mlp_shape",
    }
    if set(result["kernels"]) != expected:
        problems.append(f"kernels {sorted(result['kernels'])}")
    for name, row in result["kernels"].items():
        if len(row["rates"]) != 3 or not all(r > 0 for r in row["rates"]):
            problems.append(f"{name}: bad rates {row['rates']}")
    json.dumps(result)  # must be serializable
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--output", default="roofline_probe.json")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--blocks", type=int, default=30)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--require_gpu", action="store_true")
    args = parser.parse_args(argv)
    if torch is None:
        raise SystemExit("torch is required")
    if args.selftest:
        problems = selftest()
        for problem in problems:
            print("SELFTEST PROBLEM:", problem)
        print("roofline_probe selftest:", "FAILED" if problems else "ok")
        return 1 if problems else 0
    result = probe(args)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1)
    print(text_report(result))
    print("written:", args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
