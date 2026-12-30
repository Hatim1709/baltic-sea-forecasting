"""Focused launch safeguards for the real-data graph-parallel entry point."""

# Standard library
import random
from types import SimpleNamespace

# Third-party
import numpy as np
import pytest
import torch

# First-party
from neural_lam import train_graph_parallel
from neural_lam.train_graph_parallel import (
    _compare_gradient,
    _compare_update,
    _digest,
    _launch_geometry,
    _rng_state,
    _set_rng_state,
    _step_loss,
    main,
    parse_args,
)
from neural_lam.graph_parallel_training import GraphParallelInstances
from neural_lam.models.ar_model import ARModel
from neural_lam.sharded_adamw import ShardedAdamW
from neural_lam.train_model import build_parser, check_optimizer_sharding

BASE_ARGS = [
    "--config_path",
    "config.yaml",
    "--partition-dir",
    "owners",
    "--gp-output-dir",
    "run",
]


def test_runner_defaults_and_shared_parser_defaults():
    bridge = parse_args(BASE_ARGS)
    assert bridge.model == "graph_efm"
    assert bridge.epochs == bridge.batch_size == bridge.ar_steps_train == 1
    assert bridge.gp_max_steps == 1 and bridge.num_workers == 0
    assert bridge.hidden_dim == 16 and bridge.hidden_dim_grid == 8
    assert bridge.lr == bridge.min_lr == 0.001
    assert bridge.precision == 32
    assert not bridge.gp_skip_first_step_check
    assert not bridge.grad_checkpointing and bridge.crps_weight == 0
    assert bridge.ckpt_policy == "off" and not bridge.compile_layers
    assert bridge.gp_mode == "sharded" and bridge.optimizer_sharding == "none"
    legacy = build_parser().parse_args([])
    assert legacy.model == "graphcast"
    assert legacy.epochs == 200 and legacy.batch_size == 4


@pytest.mark.parametrize(
    "arguments",
    [
        ["--ar_steps_train", "2"],
        ["--grad_checkpointing"],
        ["--precision", "bf16-mixed"],
        ["--train_distr_crps"],
        ["--devices", "0", "1"],
        ["--gp-max-steps", "0"],
        ["--limit_train_batches", "0"],
        ["--optimizer", "soap"],
        ["--optimizer_sharding", "zero1"],
        ["--model", "graph_fm"],
        ["--use_atmosphere_g2m"],
        ["--compile_layers"],
        ["--ckpt_policy", "selective"],
        ["--gp-mode", "assembled"],
        ["--gp-mode", "owner_valid"],
    ],
)
def test_reject_unsupported_or_empty_runs(arguments):
    with pytest.raises(SystemExit) as error:
        parse_args(BASE_ARGS + arguments)
    assert error.value.code == 2


def test_batch_digest_includes_values_and_shapes():
    batch = (torch.tensor([[1.0, 2.0]]), [torch.tensor([4])])
    assert _digest(batch) == _digest((batch[0].clone(), [batch[1][0].clone()]))
    assert _digest(batch) != _digest((batch[0] + 1, batch[1]))
    assert _digest(batch) != _digest((batch[0].reshape(2, 1), batch[1]))


def test_reference_rng_restore_replays_all_cpu_random_sources():
    device = torch.device("cpu")
    original = _rng_state(device)
    try:
        random.seed(314)
        np.random.seed(314)
        torch.manual_seed(314)
        before = _rng_state(device)
        expected = (random.random(), np.random.rand(3), torch.randn(3))
        _set_rng_state(before, device)
        actual = (random.random(), np.random.rand(3), torch.randn(3))
        assert actual[0] == expected[0]
        np.testing.assert_array_equal(actual[1], expected[1])
        torch.testing.assert_close(actual[2], expected[2], rtol=0, atol=0)
    finally:
        _set_rng_state(original, device)


def test_missing_launcher_rejected_before_loading_data(monkeypatch):
    monkeypatch.delenv("RANK", raising=False)
    with pytest.raises(RuntimeError, match="Launch with torchrun"):
        main(BASE_ARGS)


@pytest.mark.parametrize("size", [1, 2, 3, 4])
def test_launch_geometry_accepts_variable_rank_counts(size):
    assert _launch_geometry(
        {"WORLD_SIZE": str(size), "RANK": str(size - 1), "LOCAL_RANK": "0"}
    ) == (size, size - 1, 0)


@pytest.mark.parametrize("size,rank,local", [(0, 0, 0), (2, 2, 0), (2, 0, -1)])
def test_launch_geometry_rejects_invalid_ranks(size, rank, local):
    with pytest.raises(RuntimeError, match="Invalid torchrun"):
        _launch_geometry(
            {
                "WORLD_SIZE": str(size),
                "RANK": str(rank),
                "LOCAL_RANK": str(local),
            }
        )


def test_gradient_comparison_accepts_small_reduction_cancellation():
    expected = torch.tensor([1e6, -1e6, 3.5])
    actual = expected + torch.tensor([0.0625, -0.0625, 0.001])
    statistics = _compare_gradient(actual, expected, rtol=1e-4, atol=1e-5)
    assert statistics["pointwise_mismatches"] == 1
    assert statistics["relative_l2_error"] < 1e-6
    assert statistics["scaled_l2_error"] < 1
    assert statistics["scaled_max_error"] < 1


@pytest.mark.parametrize(
    "actual,expected",
    [
        ([1.01e6, -1e6, 3.5], [1e6, -1e6, 3.5]),
        ([0.0, 0.0, 0.001], [0.0, 0.0, 0.0]),
        ([float("nan")], [1.0]),
    ],
)
def test_gradient_comparison_rejects_material_errors(actual, expected):
    with pytest.raises(AssertionError):
        _compare_gradient(
            torch.tensor(actual), torch.tensor(expected), rtol=1e-4, atol=1e-5
        )


def test_gradient_comparison_preserves_unused_gradient_semantics():
    assert _compare_gradient(None, None, rtol=1e-4, atol=1e-5) is None
    with pytest.raises(AssertionError, match="presence differs"):
        _compare_gradient(torch.zeros(1), None, rtol=1e-4, atol=1e-5)


def test_gradient_comparison_rejects_shape_and_dtype_changes():
    with pytest.raises(AssertionError, match="shapes differ"):
        _compare_gradient(
            torch.zeros(1, 2), torch.zeros(2), rtol=1e-4, atol=1e-5
        )
    with pytest.raises(AssertionError, match="dtypes differ"):
        _compare_gradient(
            torch.zeros(2), torch.zeros(2).double(), rtol=1e-4, atol=1e-5
        )


def test_update_comparison_counts_sign_flips_of_rounding_level_gradients():
    # Values of job 102099: one weight moved by +lr here and -lr serial
    # because its gradient, 1e-9 of the largest in the tensor, changed sign.
    serial = torch.tensor([0.5, -0.25, 0.035])
    here = serial + torch.tensor([0.0, 0.0, 0.002])
    statistics = _compare_update(
        here,
        serial,
        torch.tensor([595415.0, -3.0, -6.4e-4]),
        torch.tensor([595415.0, -3.0, 6.1e-5]),
        rtol=1e-4,
        atol=1e-5,
    )
    assert statistics["sign_sensitive_elements"] == 1
    assert abs(statistics["largest_sign_sensitive_difference"] - 0.002) < 1e-6
    assert statistics["max_absolute_error"] == 0.0
    # A gradient that is exactly zero in one run gives no update there.
    statistics = _compare_update(
        serial + torch.tensor([0.0, 0.0, 0.001]),
        serial,
        torch.tensor([1.0, -3.0, 0.0]),
        torch.tensor([1.0, -3.0, 0.016]),
        rtol=1e-4,
        atol=1e-5,
    )
    assert statistics["sign_sensitive_elements"] == 1


@pytest.mark.parametrize(
    "here_gradient,serial_gradient",
    [
        ([1.0, -3.0, 2.0], [1.0, -3.0, 2.0]),
        ([1.0, -3.0, 2.0], [1.0, -3.0, 2.5]),
        (None, None),
    ],
)
def test_update_comparison_rejects_differences_with_equal_gradient_signs(
    here_gradient, serial_gradient
):
    serial = torch.tensor([0.5, -0.25, 0.035])
    here = serial + torch.tensor([0.0, 0.0, 0.002])
    as_tensor = lambda v: None if v is None else torch.tensor(v)  # noqa: E731
    with pytest.raises(AssertionError):
        _compare_update(
            here,
            serial,
            as_tensor(here_gradient),
            as_tensor(serial_gradient),
            rtol=1e-4,
            atol=1e-5,
        )


def test_update_comparison_accepts_equal_updates_and_rejects_shapes():
    value = torch.tensor([0.5, -0.25])
    statistics = _compare_update(value, value, None, None, 1e-4, 1e-5)
    assert statistics["sign_sensitive_elements"] == 0
    with pytest.raises(AssertionError, match="shape or dtype"):
        _compare_update(value, value.double(), None, None, 1e-4, 1e-5)
    with pytest.raises(AssertionError):
        _compare_update(
            torch.tensor([float("nan")]),
            torch.tensor([1.0]),
            torch.tensor([1.0]),
            torch.tensor([1.0]),
            1e-4,
            1e-5,
        )


@pytest.mark.parametrize(
    "arguments,message",
    [
        (["--graph_parallel_gpus", "0"], "needs --graph_parallel_gpus"),
        (["--graph_parallel_gpus", "2", "--optimizer", "muon"], "adamw only"),
        (["--graph_parallel_gpus", "2", "--optimizer", "soap"], "adamw only"),
    ],
)
def test_optimizer_sharding_rejects_other_reductions(arguments, message):
    args = build_parser().parse_args(
        ["--optimizer_sharding", "zero1"] + arguments
    )
    with pytest.raises(ValueError, match=message):
        check_optimizer_sharding(args)


def test_optimizer_sharding_builds_sharded_adamw():
    args = build_parser().parse_args(
        [
            "--optimizer_sharding",
            "zero1",
            "--graph_parallel_gpus",
            "2",
            "--grad_clip",
            "0.7",
        ]
    )
    check_optimizer_sharding(args)
    module = torch.nn.Linear(3, 2)
    module.args = args
    optimizer = ARModel.configure_optimizers(module)["optimizer"]
    assert isinstance(optimizer, ShardedAdamW)
    assert optimizer.max_grad_norm == 0.7
    args.optimizer_sharding = "zero2"
    with pytest.raises(ValueError, match="was removed"):
        ARModel.configure_optimizers(module)
    args.optimizer_sharding = "zero1"
    # Left open by a loop that sums the gradients itself: no sharding
    replicated = build_parser().parse_args([])
    assert replicated.optimizer_sharding == "auto"
    module.args = replicated
    plain = ARModel.configure_optimizers(module)["optimizer"]
    assert type(plain) is torch.optim.AdamW
    # Same hyperparameters, so checkpoints are interchangeable.
    assert optimizer.param_groups[0].keys() == plain.param_groups[0].keys()
    for key in ("lr", "betas", "eps", "weight_decay"):
        assert optimizer.param_groups[0][key] == plain.param_groups[0][key]
    args.optimizer = "muon"
    module.args = args
    with pytest.raises(ValueError, match="adamw only"):
        ARModel.configure_optimizers(module)


def test_instances_hand_the_reduction_to_sharded_adamw():
    callback = GraphParallelInstances("plan", "graph", 2, "sharded", 0)
    callback.layout = SimpleNamespace(instances=3)
    sharded = ShardedAdamW(torch.nn.Linear(3, 2).parameters())
    trainer = SimpleNamespace(optimizers=[sharded], gradient_clip_val=None)
    callback._configure_optimizers(trainer)
    assert callback.sharded_optimizer
    assert sharded.gradient_scale == 1 / 3 and sharded.group is None
    # The callback must not sum as well: with no layout it would fail.
    callback.layout = None
    callback.on_after_backward(trainer, None)
    callback.layout = SimpleNamespace(instances=3)
    with pytest.raises(ValueError, match="max_grad_norm"):
        callback._configure_optimizers(
            SimpleNamespace(optimizers=[sharded], gradient_clip_val=1.0)
        )
    other = torch.optim.AdamW(torch.nn.Linear(3, 2).parameters())
    with pytest.raises(ValueError, match="mixed"):
        callback._configure_optimizers(
            SimpleNamespace(optimizers=[sharded, other], gradient_clip_val=None)
        )
    callback._configure_optimizers(
        SimpleNamespace(optimizers=[other], gradient_clip_val=None)
    )
    assert not callback.sharded_optimizer


def test_older_checkpoint_spelling_maps_onto_the_policy():
    args = parse_args(BASE_ARGS + ["--checkpoint_granularity", "layer"])
    assert args.ckpt_policy == "internal"


def test_model_is_built_with_its_checkpoint_policy(monkeypatch):
    """The runner has to apply --ckpt_policy itself: the constructor of
    ARModel cannot, because its layers do not exist yet."""
    applied = []

    class Model:
        def __init__(self, args, **_kwargs):
            self.args = args

        def update_checkpointing(self, ar_steps_train):
            applied.append((self.args.ckpt_policy, ar_steps_train))

    class Module:
        train_dataset, val_dataset = [0], [0]

        def __init__(self, **_kwargs):
            pass

        def setup(self, stage):
            pass

    datastore = SimpleNamespace(root_path="root")
    config = SimpleNamespace(training=SimpleNamespace())
    monkeypatch.setattr(
        train_graph_parallel,
        "load_config_and_datastores",
        lambda **_kwargs: (config, datastore, *[None] * 5),
    )
    monkeypatch.setattr(train_graph_parallel, "WeatherDataModule", Module)
    monkeypatch.setattr(train_graph_parallel, "GraphEFM", Model)
    args = parse_args(BASE_ARGS + ["--ckpt_policy", "latent+internal"])
    train_graph_parallel._build_data_and_model(args)
    assert applied == [("latent+internal", 1)]


@pytest.mark.parametrize("latent", [False, True])
def test_step_loss_captures_the_predictions_of_every_policy(latent):
    class Model:
        ckpt_latent = latent

        def step_checkpoint_active(self, step=None):
            return True

        def compute_step_loss(self):
            return 1.0, 2.0, torch.ones(2), torch.zeros(2)

        def compute_step_loss_latent_split(self):
            return 1.0, 2.0, torch.full((2,), 3.0), torch.zeros(2)

        def training_step(self, batch):
            if self.ckpt_latent:
                return self.compute_step_loss_latent_split()[0]
            return self.compute_step_loss()[0]

    model = Model()
    loss, predictions = _step_loss(model, None, capture_predictions=True)
    assert loss == 1.0 and len(predictions) == 1
    assert predictions[0][0][0] == (3.0 if latent else 1.0)
    # The wrapper is gone again
    _step_loss(model, None, capture_predictions=True)
    assert len(predictions) == 1
