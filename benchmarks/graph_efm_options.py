"""End-to-end check of the exact speed-up options on a real GraphEFM.

Builds GraphEFM exactly as neural_lam.train_model does (same argument parser,
config and data module), takes one training batch and runs, with identical
weights and random numbers:

  * one training step of the CRPS stage (ELBO + 2 prior trajectories),
    forward + backward
  * one ensemble forecast (sample_trajectories without gradients)

once as baseline and once per variant. Every variant computes the same
function, so the loss must be equal up to rounding (for
--share_latent_independent bitwise in the forward pass), the gradients equal
up to rounding, and the forecast equal up to rounding. It reports the time
of each step and the memory autograd keeps for the backward pass (and the
CUDA peak on a GPU).

Example (repository root, sample data in DATA):

    python benchmarks/graph_efm_options.py \\
        --config_path $DATA/global_ocean_1.yaml --graph global_cluster_graph \\
        --hidden_dim 256 --hidden_dim_grid 128 --hidden_dim_mesh_nodes 128 \\
        --hidden_dim_edge 64 --attention_sites all --attention_heads 1 \
        --ar_steps_eval 2

Any further train_model arguments are passed on. Variants: see VARIANTS.
"""

# Standard library
import argparse
import copy
import statistics
import sys
import time
from pathlib import Path

# Third-party
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# First-party
from neural_lam import train_model, triton_attention  # noqa: E402
from neural_lam.bipartite_attention import (  # noqa: E402
    BipartiteEdgeAttention,
)
from neural_lam.config import load_config_and_datastores  # noqa: E402
from neural_lam.weather_dataset import WeatherDataModule  # noqa: E402

# name: (model attributes, attention-layer attributes); the layer attribute
# "backend" is applied with set_backend after the others
BOTH = {"edge_assoc": True, "sender_assoc": True}
SHARE = {"share_latent_independent": True}
VARIANTS = {
    "share_latent_independent": (SHARE, {}),
    "edge_assoc": ({}, {"edge_assoc": True}),
    "sender_assoc": ({}, {"sender_assoc": True}),
    "edge+sender_assoc": ({}, BOTH),
    "share + edge+sender": (SHARE, BOTH),
    "padded + edge+sender": ({}, dict(BOTH, backend="padded")),
    "triton": ({}, {"backend": "triton"}),
    "triton + edge_assoc": ({}, {"edge_assoc": True, "backend": "triton"}),
    "triton + edge+sender": ({}, dict(BOTH, backend="triton")),
    "share + triton + edge+sender": (SHARE, dict(BOTH, backend="triton")),
    "fold_value": ({}, {"fold_value": True}),
    "edge+sender + fold": ({}, dict(BOTH, fold_value=True)),
    "padded + edge+sender + fold": (
        {}, dict(BOTH, fold_value=True, backend="padded")),
    "triton + edge+sender + fold": (
        {}, dict(BOTH, fold_value=True, backend="triton")),
    "share + triton + edge+sender + fold": (
        SHARE, dict(BOTH, fold_value=True, backend="triton")),
}
STAGE4 = ["--kl_beta", "0.1", "--crps_weight", "1e5", "--ar_steps_train", "2"]


class _Parser(Exception):
    pass


def train_model_parser():
    """The argument parser of neural_lam.train_model.main"""
    captured = {}
    original = argparse.ArgumentParser.parse_args

    def grab(self, *args, **kwargs):
        captured["parser"] = self
        raise _Parser

    argparse.ArgumentParser.parse_args = grab
    try:
        train_model.main([])
    except _Parser:
        pass
    finally:
        argparse.ArgumentParser.parse_args = original
    return captured["parser"]


def build(cli):
    args = train_model_parser().parse_args(
        ["--model", "graph_efm", "--batch_size", "1", "--num_workers", "1"]
        + STAGE4
        + cli
    )
    stores = load_config_and_datastores(config_path=args.config_path)
    config, datastore, boundary, atmosphere, stats, stats_b, stats_a = stores
    data = WeatherDataModule(
        datastore=datastore,
        datastore_boundary=boundary,
        datastore_atmosphere=atmosphere,
        statistics_datastore=stats,
        statistics_datastore_boundary=stats_b,
        statistics_datastore_atmosphere=stats_a,
        ar_steps_train=args.ar_steps_train,
        ar_steps_eval=args.ar_steps_eval,
        input_steps=args.input_steps,
        standardize=True,
        num_past_forcing_steps=args.num_past_forcing_steps,
        num_future_forcing_steps=args.num_future_forcing_steps,
        current_forcing_step=bool(args.current_forcing_step),
        current_boundary_step=bool(args.current_boundary_step),
        current_atmosphere_step=bool(args.current_atmosphere_step),
        num_past_boundary_steps=args.num_past_boundary_steps,
        num_future_boundary_steps=args.num_future_boundary_steps,
        num_past_atmosphere_steps=args.num_past_atmosphere_steps,
        num_future_atmosphere_steps=args.num_future_atmosphere_steps,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_atmosphere_g2m=args.use_atmosphere_g2m,
        density_channel=getattr(config.training, "density_channel", None),
        train_distr_crps=args.train_distr_crps,
        seed=args.seed,
    )
    data.setup("fit")
    batch = next(iter(data.train_dataloader()))
    torch.manual_seed(args.seed)
    model = train_model.MODELS[args.model](
        args,
        config=config,
        datastore=datastore,
        datastore_boundary=boundary,
        datastore_atmosphere=atmosphere,
        statistics_datastore=stats,
        statistics_datastore_boundary=stats_b,
        statistics_datastore_atmosphere=stats_a,
    )
    model.log_dict = lambda *a, **k: None  # no trainer attached
    model.log = lambda *a, **k: None
    return args, model, batch


def with_variant(model, model_attrs, layer_attrs):
    variant = copy.deepcopy(model)
    for name, value in model_attrs.items():
        setattr(variant, name, value)
    for module in variant.modules():
        if isinstance(module, BipartiteEdgeAttention):
            for name, value in layer_attrs.items():
                if name == "fold_value":  # as the constructor does
                    value = value and module.residual == "receiver"
                if name != "backend":
                    setattr(module, name, value)
            if "backend" in layer_attrs:
                module.set_backend(layer_attrs["backend"])
    return variant


def to_device(batch, device):
    return [b.to(device) if torch.is_tensor(b) else b for b in batch]


def saved_bytes(function):
    """Bytes of all tensors autograd keeps for backward while running"""
    storages = {}

    def pack(tensor):
        # Each storage once (the same tensor kept by several operations)
        storage = tensor.untyped_storage()
        storages[storage.data_ptr()] = storage.nbytes()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        result = function()
    return result, sum(storages.values())


def train_step(model, batch, seed, bf16, device):
    model.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
        loss, saved = saved_bytes(lambda: model.training_step(batch))
    loss.backward()
    grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), grads, saved


def forecast(model, batch, seed, bf16, device, members):
    init, target, forcing, boundary, atmosphere = batch[:5]
    torch.manual_seed(seed)
    with torch.no_grad(), torch.autocast(
        device, dtype=torch.bfloat16, enabled=bf16
    ):
        means, _ = model.sample_trajectories(
            init, forcing, boundary, atmosphere, target, members
        )
    return means


def timed(function, device, repeats):
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    times = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter()
        function()
        sync()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def rel(a, b):
    return ((a.float() - b.float()).norm() / a.float().norm().clamp_min(1e-30)).item()


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--members", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--variants", nargs="*", default=None,
                        help="default: all that can run on the device")
    own, cli = parser.parse_known_args()
    if own.variants is None:
        own.variants = [
            name for name, (_, layer) in VARIANTS.items()
            if layer.get("backend") != "triton"
            or triton_attention.available(own.device)
        ]

    args, base, batch = build(cli)
    base = base.to(own.device)
    batch = to_device(batch, own.device)
    print(f"device {own.device}, bf16 {own.bf16}, members {own.members}, "
          f"hidden_dim {args.hidden_dim}, sites {args.attention_sites}")

    def run(model):
        loss, grads, saved = train_step(model, batch, 0, own.bf16, own.device)
        traj = forecast(model, batch, 1, own.bf16, own.device, own.members)
        t_train = timed(lambda: train_step(model, batch, 0, own.bf16, own.device), own.device, own.repeats)
        t_fc = timed(lambda: forecast(model, batch, 1, own.bf16, own.device, own.members), own.device, own.repeats)
        peak = float("nan")
        if own.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            train_step(model, batch, 0, own.bf16, own.device)
            peak = torch.cuda.max_memory_allocated() / 2**20
        return loss, grads, saved, traj, t_train, t_fc, peak

    ref = run(base)
    print(f"{'variant':26s} {'train s':>8s} {'forecast s':>10s} {'saved MiB':>9s} "
          f"{'peak MiB':>8s} {'loss diff':>9s} {'max grad diff':>13s} {'forecast diff':>13s}")
    print(f"{'baseline':26s} {ref[4]:8.2f} {ref[5]:10.2f} {ref[2] / 2**20:9.0f} {ref[6]:8.0f}")
    for name in own.variants:
        model = with_variant(base, *VARIANTS[name])
        out = run(model)
        grad_diff = max(rel(ref[1][n], g) for n, g in out[1].items())
        assert out[1].keys() == ref[1].keys(), "different parameters with gradients"
        print(f"{name:26s} {out[4]:8.2f} {out[5]:10.2f} {out[2] / 2**20:9.0f} {out[6]:8.0f} "
              f"{rel(ref[0], out[0]):9.1e} {grad_diff:13.1e} {rel(ref[3], out[3]):13.1e}")


if __name__ == "__main__":
    main()
