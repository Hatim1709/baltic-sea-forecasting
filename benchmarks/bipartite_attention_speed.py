"""Speed and equality check: BipartiteEdgeAttention now vs. an earlier revision.

For each GraphEFM site type it builds the layer of the baseline revision and
the current layer with every aggregation backend (scatter, csr, padded; with
--compile also each under torch.compile), all with the same weights. It runs
forward + backward on random inputs at the sizes of the Njord global cluster
graph and reports the median time, the speed-up over the baseline, peak memory
and the largest relative difference of outputs and gradients (all variants
compute the same function, so this should be at the level of rounding).

Run from the repository root, e.g. on a GPU node:

    python benchmarks/bipartite_attention_speed.py --device cuda --bf16
    python benchmarks/bipartite_attention_speed.py --device cuda --bf16 --compile
    python benchmarks/bipartite_attention_speed.py --device cuda --bf16 --d 1024

Graph sizes: level 0 has 8456 mesh nodes with 48546 same-level edges, level 1
2097 nodes; every level-0 node has one parent; 42348 grid nodes. The grid edge
counts are assumptions (one mesh node per grid node, as in a K-means cluster
graph); pass --grid-edges-per-node to change them.
"""

# Standard library
import argparse
import importlib.util
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# Third-party
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# First-party
from neural_lam.bipartite_attention import (  # noqa: E402
    BACKENDS,
    BipartiteEdgeAttention as Current,
)


def load_baseline(rev):
    """BipartiteEdgeAttention as it was at git revision rev."""
    source = subprocess.run(
        ["git", "show", f"{rev}:neural_lam/bipartite_attention.py"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout.replace("from . import utils", "from neural_lam import utils")
    path = Path(tempfile.mkdtemp()) / "bipartite_attention_baseline.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location("baseline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BipartiteEdgeAttention


def random_edges(n_send, n_rec, per_rec, gen):
    """Every receiver gets per_rec random senders (per_rec=1: one parent)."""
    receivers = torch.arange(n_rec).repeat_interleave(per_rec)
    senders = torch.randint(n_send, (len(receivers),), generator=gen)
    return torch.stack([senders, receivers])


def sites(d, grid_edges):
    """(name, n_send, n_rec, edges per receiver, send/rec/edge dims, self)"""
    dg = d // 2  # grid and mesh-node embeddings are d/2, grid edges d/4
    return [
        ("intra level 0 (self)", 8456, 8456, 6, (d, d, d), True),
        ("intra level 1 (self)", 2097, 2097, 6, (d, d, d), True),
        ("up 0->1", 8456, 2097, 4, (d, d, d), False),
        ("down 1->0 (1 parent)", 2097, 8456, 1, (d, d, d), False),
        ("g2m grid->mesh", 42348, 8456, 5 * grid_edges, (dg, dg, d // 4), False),
        ("m2g mesh->grid", 8456, 42348, grid_edges, (dg, dg, d // 4), False),
    ]


def run(layer, send, rec, edges, self_att, bf16, device):
    send = send.detach().requires_grad_()
    rec_in = send if self_att else rec.detach().requires_grad_()
    edges = edges.detach().requires_grad_()
    with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
        out = layer(send, rec_in, edges)
    out.float().square().mean().backward()
    grads = [send.grad, edges.grad] + [
        p.grad for p in layer.parameters() if p.grad is not None
    ]
    return out.detach().float(), grads


def timed(layer, inputs, args):
    sync = torch.cuda.synchronize if args.device == "cuda" else (lambda: None)
    times = []
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for i in range(args.warmup + args.repeats):
        layer.zero_grad(set_to_none=True)
        sync()
        start = time.perf_counter()
        run(layer, *inputs, args.bf16, args.device)
        sync()
        if i >= args.warmup:
            times.append(time.perf_counter() - start)
    peak = (
        torch.cuda.max_memory_allocated() / 2**20
        if args.device == "cuda" else float("nan")
    )
    return statistics.median(times) * 1e3, peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-rev", default="2c3db7d",
                        help="git revision with the layer to compare against")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--bf16", action="store_true", help="bf16 autocast, as in training")
    parser.add_argument("--d", type=int, default=256, help="hidden_dim")
    parser.add_argument("--heads", type=int, default=1)
    parser.add_argument("--edge-mode", default="key_value", choices=("key_value", "bias"))
    parser.add_argument("--grid-edges-per-node", type=int, default=1)
    parser.add_argument("--compile", action="store_true",
                        help="also time every backend under torch.compile")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()

    Baseline = load_baseline(args.baseline_rev)
    variants = [(backend, False) for backend in BACKENDS]
    if args.compile:
        variants += [(backend, True) for backend in BACKENDS]
    gen = torch.Generator().manual_seed(0)
    print(f"device {args.device}, bf16 {args.bf16}, d={args.d}, heads {args.heads}, "
          f"edge mode {args.edge_mode}, baseline {args.baseline_rev}")
    print(f"{'site':24s} {'variant':18s} {'ms':>8s} {'speed-up':>8s} "
          f"{'peak MiB':>8s} {'max rel. diff':>13s}")
    for name, n_send, n_rec, per_rec, (ds, dr, de), self_att in sites(
        args.d, args.grid_edges_per_node
    ):
        ei = random_edges(n_send, n_rec, per_rec, gen)
        kw = dict(num_rec=n_rec, edge_mode=args.edge_mode,
                  residual="receiver" if self_att else "aggregate")
        inputs = (
            torch.randn(1, n_send, ds, generator=gen).to(args.device),
            torch.randn(1, n_rec, dr, generator=gen).to(args.device),
            torch.randn(1, ei.shape[1], de, generator=gen).to(args.device),
            self_att,
        )
        torch.manual_seed(1)
        old = Baseline(ei, ds, dr, de, args.heads, **kw).to(args.device)
        out_old, grads_old = run(old, *inputs, args.bf16, args.device)
        old_grads = {n: p.grad for n, p in old.named_parameters()}
        t_old, m_old = timed(old, inputs, args)
        print(f"{name:24s} {'baseline':18s} {t_old:8.2f} {'':>8s} {m_old:8.0f}")

        for backend, compiled in variants:
            torch.manual_seed(1)
            new = Current(ei, ds, dr, de, args.heads, backend=backend,
                          compile_aggregation=compiled, **kw).to(args.device)
            if new.single_edge and (backend, compiled) != ("scatter", False):
                continue  # one fast path, independent of backend and compile
            out_new, grads_new = run(new, *inputs, args.bf16, args.device)
            diffs = [((out_old - out_new).norm() / out_old.norm()).item()]
            diffs += [((a - b).norm() / a.norm().clamp_min(1e-30)).item()
                      for a, b in zip(grads_old[:2], grads_new[:2])]
            for n, p in new.named_parameters():
                g = old_grads[n]
                if p.grad is None:  # frozen (single-edge site): old grad is 0
                    assert g.abs().max() == 0, n
                else:
                    diffs.append(((g - p.grad).norm() / g.norm().clamp_min(1e-30)).item())
            t_new, m_new = timed(new, inputs, args)
            label = backend + (" +compile" if compiled else "")
            if new.single_edge:
                label = "single-edge path"
            print(f"{'':24s} {label:18s} {t_new:8.2f} {t_old / t_new:7.2f}x "
                  f"{m_new:8.0f} {max(diffs):13.1e}")


if __name__ == "__main__":
    main()
