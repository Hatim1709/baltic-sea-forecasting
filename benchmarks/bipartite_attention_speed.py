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
    python benchmarks/bipartite_attention_speed.py --device cuda --bf16 --assoc

"saved MiB" is the memory autograd keeps for the backward pass (activations,
each storage counted once, including inputs it keeps alive), measured the
same way on CPU and GPU; "peak MiB" is the CUDA peak.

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
from neural_lam import triton_attention  # noqa: E402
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
    """(name, n_send, n_rec, edges per receiver, send/rec/edge dims, self,
    residual as at the decoder's site)"""
    dg = d // 2  # grid and mesh-node embeddings are d/2, grid edges d/4
    return [
        ("intra level 0 (self)", 8456, 8456, 6, (d, d, d), True, "receiver"),
        ("intra level 1 (self)", 2097, 2097, 6, (d, d, d), True, "receiver"),
        ("up 0->1", 8456, 2097, 4, (d, d, d), False, "receiver"),
        ("down 1->0 (1 parent)", 2097, 8456, 1, (d, d, d), False,
         "aggregate"),
        ("g2m grid->mesh", 42348, 8456, 5 * grid_edges, (dg, dg, d // 4),
         False, "aggregate"),
        ("m2g mesh->grid", 8456, 42348, grid_edges, (dg, dg, d // 4), False,
         "receiver"),
    ]


def run(layer, send, rec, edges, self_att, bf16, device, saved=None):
    """Forward + backward. saved: list, gets the bytes of all tensors
    autograd keeps for the backward pass (activation memory)"""
    send = send.detach().requires_grad_()
    rec_in = send if self_att else rec.detach().requires_grad_()
    edges = edges.detach().requires_grad_()
    storages = {}

    def pack(tensor):
        # Count each storage once: the same tensor kept by several
        # operations does not take memory twice
        storage = tensor.untyped_storage()
        storages[storage.data_ptr()] = storage.nbytes()
        return tensor

    with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            out = layer(send, rec_in, edges)
    if saved is not None:
        saved.append(sum(storages.values()))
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
    parser.add_argument("--grid-edges-per-node", type=int, default=1)
    parser.add_argument("--compile", action="store_true",
                        help="also time every backend under torch.compile")
    parser.add_argument("--fold", action="store_true",
                        help="also time fold_value (alone and with the "
                        "associativity options)")
    parser.add_argument("--assoc", action="store_true",
                        help="also time edge_assoc / sender_assoc (each "
                        "backend, and under --compile also compiled)")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()

    Baseline = load_baseline(args.baseline_rev)
    flags = [{}]
    if args.assoc:
        flags += [{"edge_assoc": True}, {"sender_assoc": True},
                  {"edge_assoc": True, "sender_assoc": True}]
    if args.fold:  # only where the residual is "receiver"
        flags += [{"fold_value": True},
                  {"edge_assoc": True, "fold_value": True},
                  {"edge_assoc": True, "sender_assoc": True,
                   "fold_value": True}]
    backends = [b for b in BACKENDS
                if b != "triton" or triton_attention.available(args.device)]
    variants = [(backend, False, f) for f in flags for backend in backends]
    if args.compile:  # the triton kernels are fused already
        variants += [(backend, True, f) for f in flags for backend in backends
                     if backend != "triton"]
    # triton: sender_assoc only together with edge_assoc
    variants = [(b, c, f) for b, c, f in variants
                if not (b == "triton" and f.get("sender_assoc")
                        and not f.get("edge_assoc"))]
    gen = torch.Generator().manual_seed(0)
    print(f"device {args.device}, bf16 {args.bf16}, d={args.d}, heads {args.heads}, "
          f"baseline {args.baseline_rev}")
    print(f"{'site':22s} {'variant':30s} {'ms':>8s} {'speed-up':>8s} "
          f"{'saved MiB':>9s} {'peak MiB':>8s} {'max rel. diff':>13s}")
    for name, n_send, n_rec, per_rec, (ds, dr, de), self_att, residual in sites(
        args.d, args.grid_edges_per_node
    ):
        ei = random_edges(n_send, n_rec, per_rec, gen)
        kw = dict(num_rec=n_rec,
                  residual=residual)
        inputs = (
            torch.randn(1, n_send, ds, generator=gen).to(args.device),
            torch.randn(1, n_rec, dr, generator=gen).to(args.device),
            torch.randn(1, ei.shape[1], de, generator=gen).to(args.device),
            self_att,
        )
        torch.manual_seed(1)
        old = Baseline(ei, ds, dr, de, args.heads, **kw).to(args.device)
        saved_old = []
        out_old, grads_old = run(old, *inputs, args.bf16, args.device, saved_old)
        old_grads = {n: p.grad for n, p in old.named_parameters()}
        t_old, m_old = timed(old, inputs, args)
        print(f"{name:22s} {'baseline':30s} {t_old:8.2f} {'':>8s} "
              f"{saved_old[0] / 2**20:9.1f} {m_old:8.0f}")

        for backend, compiled, flag in variants:
            if flag.get("fold_value") and residual != "receiver":
                continue  # fold_value does nothing at "aggregate" sites
            if backend == "triton" and flag.get("fold_value") and not flag.get(
                    "edge_assoc"):
                continue  # triton: fold_value needs edge_assoc
            torch.manual_seed(1)
            new = Current(ei, ds, dr, de, args.heads, backend=backend,
                          compile_aggregation=compiled, **flag, **kw).to(args.device)
            if new.single_edge and (compiled or backend != "scatter" or (
                    flag and flag != {"fold_value": True})):
                continue  # one fast path; only fold_value changes it
            saved_new = []
            out_new, grads_new = run(new, *inputs, args.bf16, args.device, saved_new)
            diffs = [((out_old - out_new).norm() / out_old.norm()).item()]
            diffs += [((a - b).norm() / a.norm().clamp_min(1e-30)).item()
                      for a, b in zip(grads_old[:2], grads_new[:2])]
            for n, p in new.named_parameters():
                g = old_grads[n]
                if p.grad is None:  # frozen (single-edge site): old grad is 0
                    assert g.abs().max() == 0, n
                elif n == "k_proj.bias":  # zero gradient (softmax cancels it)
                    continue
                else:
                    diffs.append(((g - p.grad).norm() / g.norm().clamp_min(1e-30)).item())
            t_new, m_new = timed(new, inputs, args)
            label = backend + (" +compile" if compiled else "")
            label += "".join(f" +{k}" for k in flag)
            if new.single_edge:
                label = "single-edge path"
            print(f"{'':22s} {label:30s} {t_new:8.2f} {t_old / t_new:7.2f}x "
                  f"{saved_new[0] / 2**20:9.1f} {m_new:8.0f} {max(diffs):13.1e}")


if __name__ == "__main__":
    main()
