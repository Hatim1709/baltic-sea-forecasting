"""The options train_model fills in from the launch (run_defaults.py)."""

# Third-party
import pytest
import torch

# First-party
from neural_lam import run_defaults
from neural_lam.train_model import build_parser, check_optimizer_sharding


def _resolve(monkeypatch, gpus, *options):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: gpus > 0)
    args = build_parser().parse_args(["--model", "graph_efm", *options])
    run_defaults.resolve(args, max(gpus, 1))
    check_optimizer_sharding(args)
    return (
        args.graph_parallel_gpus,
        args.optimizer_sharding,
        args.compile_layers,
    )


def test_defaults_follow_the_number_of_gpus(monkeypatch):
    assert _resolve(monkeypatch, 0) == (0, "none", False)
    assert _resolve(monkeypatch, 1) == (0, "none", True)
    assert _resolve(monkeypatch, 4) == (4, "zero1", True)
    # Two instances of two GPUs
    split = ("--graph_parallel_gpus", "2")
    assert _resolve(monkeypatch, 4, *split) == (2, "zero1", True)


def test_every_default_can_be_switched_off(monkeypatch):
    def four(*options):
        return _resolve(monkeypatch, 4, *options)

    assert four("--graph_parallel_gpus", "0") == (0, "none", True)
    assert four("--optimizer_sharding", "none") == (4, "none", True)
    assert four("--no-compile_layers") == (4, "zero1", False)
    # Muon works on whole matrices: no error, no sharding
    assert four("--optimizer", "muon") == (4, "none", True)


@pytest.mark.parametrize(
    "options",
    [
        ("--model", "graphcast"),
        ("--model", "FlowMap"),
        ("--eval", "test"),
    ],
)
def test_other_models_and_evaluation_run_as_before(monkeypatch, options):
    assert _resolve(monkeypatch, 4, *options) == (0, "none", False)


def test_distributed_crps_is_not_split(monkeypatch):
    assert _resolve(monkeypatch, 4, "--train_distr_crps")[:2] == (0, "none")


def test_example_plots_only_where_whole_fields_exist(monkeypatch):
    def plots(gpus, *options):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        args = build_parser().parse_args(["--model", "graph_efm", *options])
        return run_defaults.resolve(args, gpus).n_example_pred

    assert plots(1) == 1
    assert plots(4) == 0
    assert plots(4, "--graph_parallel_gpus", "0") == 1
    assert plots(1, "--n_example_pred", "3") == 3
    with pytest.raises(SystemExit, match="n_example_pred 0"):
        plots(4, "--n_example_pred", "1")


def test_options_that_do_not_depend_on_the_launch():
    args = build_parser().parse_args([])
    assert args.ckpt_policy == "auto"
    assert args.deterministic == "off"
    assert args.garbage_collection == "freeze"
    assert args.halo_cache is True
    assert args.graph_parallel_mode == "sharded"


@pytest.mark.parametrize(
    "options",
    [
        ("--ckpt_policy", "selective"),
        ("--ckpt_policy", "unroll+selective"),
        ("--ckpt_policy", "latent+selective"),
        ("--optimizer_sharding", "zero2"),
        ("--attention_sites", "decoder.intra", "decoder.g2m"),
        ("--attention_sites", "all"),
        ("--attention_edge_mode", "bias"),
        ("--decoder_intra_layer", "attention"),
        ("--graph_parallel_mode", "assembled"),
        ("--graph_parallel_mode", "owner_valid"),
    ],
)
def test_removed_values_are_refused_with_a_reason(options, capsys):
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(options)
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "was removed" in message and "global-model" in message


def test_attention_within_a_mesh_level_is_accepted():
    args = build_parser().parse_args([])
    assert args.attention_sites == []
    sites = ["decoder.intra", "prior.intra", "encoder.intra"]
    options = ["--attention_sites", *sites, "--attention_heads", "4"]
    assert build_parser().parse_args(options).attention_sites == sites


def test_compiled_layers_are_refused_on_a_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    args = build_parser().parse_args(["--model", "graph_efm"])
    assert run_defaults.resolve(args, 1).compile_layers is False
    args = build_parser().parse_args(
        ["--model", "graph_efm", "--compile_layers"]
    )
    with pytest.raises(SystemExit, match="needs a GPU"):
        run_defaults.resolve(args, 1)


def test_launch_size(monkeypatch):
    def size(*options):
        return run_defaults.launch_size(build_parser().parse_args(options))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert size() == 1
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    assert size() == 4
    assert size("--devices", "2") == 1  # one id, not a count
    assert size("--devices", "0", "1") == 2
    assert size("--num_nodes", "2") == 8


def test_plan_is_looked_up_next_to_the_graph(tmp_path):
    args = build_parser().parse_args(["--graph_parallel_gpus", "3"])
    with pytest.raises(SystemExit) as error:
        run_defaults.resolve_plan(args, tmp_path)
    # Both ways out
    assert "--graph_parallel_plan" in str(error.value)
    assert "--graph_parallel_gpus 0" in str(error.value)
    plan = run_defaults.default_plan(tmp_path, 3)
    plan.parent.mkdir(parents=True)
    plan.touch()
    assert run_defaults.resolve_plan(args, tmp_path).graph_parallel_plan == str(
        plan
    )
    args.graph_parallel_plan = "elsewhere"
    run_defaults.resolve_plan(args, tmp_path)
    assert args.graph_parallel_plan == "elsewhere"
    args = build_parser().parse_args(["--graph_parallel_gpus", "0"])
    assert run_defaults.resolve_plan(args, tmp_path).graph_parallel_plan is None


def test_missing_compiler_is_reported(monkeypatch):
    monkeypatch.setattr(
        run_defaults.shutil,
        "which",
        lambda program: program if program in ("gcc", "g++") else None,
    )
    run_defaults.check_compiler({})
    run_defaults.check_compiler({"CC": "gcc -m64", "CXX": "g++"})
    with pytest.raises(RuntimeError, match="CXX=/opt/gone/g[+][+]"):
        run_defaults.check_compiler({"CXX": "/opt/gone/g++"})
    with pytest.raises(RuntimeError, match="no-compile_layers"):
        run_defaults.check_compiler({"CC": "/opt/gone/gcc"})
