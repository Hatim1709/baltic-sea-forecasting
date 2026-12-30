"""
The design of the memory/time Pareto study: ONE place that says which
variants are measured at which rollout length, how often, and with which
seeds. The Slurm script (piora_pareto.sbatch) reads it, and the aggregator
(pareto_collect.py) checks the collected data against it, so the two cannot
drift apart.

Fixed before any data of this study is collected (Hoefler & Belli: decide the
design first, do not extend it after looking at the results):

* Workload: the shared reference workload (GraphEFM, hierarchical 1 degree
  graph, width 1024, bf16-mixed, batch 1, CRPS 0, latent 16), checked by the
  benchmark runner against experiments/reference_workload.py.
* One launch = one fresh Python process = 5 warmup + 20 measured complete
  training updates. A launch contributes ONE number per metric (the mean of
  its 20 updates). Updates inside a launch are not independent samples.
* Launches per variant: LAUNCHES (default 8). Reason, from the pilot
  (benchmarks/results/piora_2026-11-20, 6 launches per policy at T=2): the
  launch-to-launch coefficient of variation of the update time was at most
  1.23 %, so 8 launches give an interval half-width of about
  t(7, 97.5%) * 1.23 % / sqrt(8) = 1.0 %, five times tighter than the 5 %
  target of docs/benchmarking.md. Peak memory differed by at most 5 MiB
  (0.03 %) between launches of one variant. This is a project choice, not a
  course rule; the aggregator reports the half-width actually reached.
* Variant order inside a session is blocked-randomized (every repeat contains
  every variant once, shuffled), so slow drifts of the GPU do not favour a
  variant.

Variant labels are explained in run_ckpt_policy_benchmark.parse_variant.

The studies are finished and their designs are kept as they ran. They contain
the three selective policies, which train_model no longer has: repeat a study
on the branch global-model.
"""

# Standard library
import argparse
import hashlib
import json

WIDTH = 1024
MEASURED = 20  # after 5 warmup updates
DEFAULT_LAUNCHES = 8
CONFIDENCE = 0.95
BOOTSTRAP_DRAWS = 10_000
PRECISION_TARGET = 0.05  # relative half-width of the 95 % interval
ANALYSIS_SEED = 2026121101  # seed of the bootstrap in pareto_collect.py

POLICIES = (
    "off",
    "unroll",
    "internal",
    "selective",
    "unroll+internal",
    "unroll+selective",
)

# stage name -> rollout length T, variants, run-order seed, purpose.
# Order = priority: stop after any stage and the data collected so far is
# still a usable (smaller) study.
STAGES = {
    "t6_main": {
        "steps": 6,
        "seed": 20261201,
        "variants": list(POLICIES) + [f"unroll@k{k}" for k in range(1, 6)],
        "purpose": "main frontier: every policy plus partial unroll at T=6 "
        "(memory from about 19 GiB to 74 GiB on an 80 GB GPU)",
    },
    "t2_main": {
        "steps": 2,
        "seed": 20261202,
        "variants": list(POLICIES) + ["unroll@k1"],
        "purpose": "short rollout (the paper's two-step phase): here "
        "per-layer checkpointing can beat unroll",
    },
    "t1_main": {
        "steps": 1,
        "seed": 20261203,
        "variants": list(POLICIES),
        "purpose": "single step, where most of the paper's training happens",
    },
    "t6_compile": {
        "steps": 6,
        "seed": 20261204,
        "variants": [
            "off",
            "unroll",
            "unroll+internal",
            "off+compile",
            "unroll+compile",
            "unroll+internal+compile",
        ],
        "purpose": "does torch.compile of the GNN layers move the frontier "
        "or change its shape? (off/unroll/unroll+internal repeated as "
        "references inside the same session, so ratios are paired)",
    },
}
DEFAULT_STAGES = list(STAGES)

# Follow-up studies (2026-12-18/19), each with its own stages and settings. The
# first study ("pareto", above) is finished and its design is unchanged, so
# its hash and its resumable session stay valid. The follow-ups differ in:
#   * non-deterministic training (train_model --non_deterministic; the first
#     study ran with deterministic algorithms forced on, about 4x slower
#     updates),
#   * ALL checkpoint policies including the latent split (latent,
#     latent+internal, latent+selective), partial step checkpointing
#     (unroll@kK, latent@kK) and torch.compile of the GNN layers, and for
#     "q025"
#   * the 0.25 degree data at the width of the team's 0.25 degree training
#     jobs (256; width 1024 does not fit one GPU there, to be checked).
# Eager and compiled variants of one rollout length run in ONE session, so
# every compile/eager ratio is paired (same GPU state, shuffled order).
# --compile_layers is only measured where it works: off, unroll, unroll@k,
# internal, latent, latent@k (neural_lam.checkpointing.compile_conflict
# refuses the nested and selective policies, see POLICIES.md).
EAGER_POLICIES = [
    "off",
    "unroll",
    "internal",
    "selective",
    "unroll+internal",
    "unroll+selective",
    "latent",
    "latent+internal",
    "latent+selective",
]


def compiled(variants):
    return [f"{variant}+compile" for variant in variants]


STAGES_NONDET = {
    "t6_nd": {
        "steps": 6,
        "seed": 20261211,
        "variants": EAGER_POLICIES
        + [f"unroll@k{k}" for k in range(1, 6)]
        + ["latent@k1", "latent@k3", "latent@k5"]
        + compiled(
            [
                "off",
                "unroll",
                "unroll@k3",
                "unroll@k5",
                "internal",
                "latent",
                "latent@k5",
            ]
        ),
        "purpose": "main frontier without forced determinism: all 9 "
        "policies, partial step checkpointing (unroll@k, latent@k) and "
        "every variant of it that torch.compile supports",
    },
    "t2_nd": {
        "steps": 2,
        "seed": 20261212,
        "variants": EAGER_POLICIES
        + ["unroll@k1", "latent@k1"]
        + compiled(
            ["off", "unroll", "unroll@k1", "internal", "latent", "latent@k1"]
        ),
        "purpose": "two-step rollout (the paper's second phase): all "
        "policies, partial and compiled variants",
    },
    "t1_nd": {
        "steps": 1,
        "seed": 20261213,
        "variants": EAGER_POLICIES
        + compiled(["off", "unroll", "internal", "latent"]),
        "purpose": "single step (most of the paper's training): all "
        "policies and the compiled variants",
    },
}
STAGES_Q025 = {
    "t1_q": {
        "steps": 1,
        "seed": 20261214,
        "variants": [
            "off",
            "unroll",
            "internal",
            "selective",
            "unroll+internal",
            "latent",
            "latent+internal",
        ]
        + compiled(["off", "unroll", "internal", "latent"]),
        "purpose": "does one forecast step fit at 0.25 degree, and which "
        "policy makes it fit? (run this stage first)",
    },
    "t2_q": {
        "steps": 2,
        "seed": 20261215,
        "variants": [
            "off",
            "unroll",
            "unroll@k1",
            "internal",
            "unroll+internal",
            "latent",
            "latent+internal",
            "latent@k1",
        ]
        + compiled(["unroll", "latent"]),
        "purpose": "two-step rollout at 0.25 degree",
    },
}

# Repeat of both follow-up studies (2026-12-24). In the first run every compiled
# variant with checkpointing failed (127 launches, CheckpointError); since the
# fix (POLICIES.md, --compile_layers) they work. The whole studies are repeated, not only the failed launches: the fix also
# changes how off+compile runs, and compiled and eager variants are only
# compared inside one session. Same settings; new are only off and internal
# compiled in t2_qf. Compiled nested policies were left out, because their memory
# grew with every update on one GPU (POLICIES.md); the *_nested studies below
# measure them with the fix.
def repeated(stage, seed, more=()):
    return {
        **stage,
        "seed": seed,
        "variants": stage["variants"] + list(more),
        "purpose": "repeat with working compiled checkpointing: "
        + stage["purpose"],
    }


STAGES_NONDET_FIXED = {
    "t6_ndf": repeated(STAGES_NONDET["t6_nd"], 20261221),
    "t2_ndf": repeated(STAGES_NONDET["t2_nd"], 20261222),
    "t1_ndf": repeated(STAGES_NONDET["t1_nd"], 20261223),
}
STAGES_Q025_FIXED = {
    "t1_qf": repeated(STAGES_Q025["t1_q"], 20261224),
    "t2_qf": repeated(
        STAGES_Q025["t2_q"], 20261225, compiled(["off", "internal"])
    ),
}

STUDIES = {
    "pareto": {
        "stages": STAGES,
        "width": WIDTH,
        "runner_flags": "",
        "launches": DEFAULT_LAUNCHES,
        "timeout": 900,
    },
    "nondet": {
        "stages": STAGES_NONDET,
        "width": WIDTH,
        "runner_flags": "--non_deterministic",
        "launches": DEFAULT_LAUNCHES,
        "timeout": 1200,
    },
    "q025": {
        "stages": STAGES_Q025,
        "width": 256,
        "runner_flags": "--scale 0p25 --non_deterministic",
        "launches": 3,
        "timeout": 2400,
    },
}
STUDIES["nondet_fixed"] = {
    **STUDIES["nondet"],
    "stages": STAGES_NONDET_FIXED,
}
STUDIES["q025_fixed"] = {**STUDIES["q025"], "stages": STAGES_Q025_FIXED}

# Add-on (2026-12-25): the compiled nested policies, after the fix of their
# memory growth. `off` and `internal+compile` connect it to the *_fixed studies.
NESTED = ["unroll+internal", "latent+internal"]


def nested_stage(steps, seed):
    return {
        "steps": steps,
        "seed": seed,
        "variants": ["off", "internal+compile"] + NESTED + compiled(NESTED),
        "purpose": "compiled nested policies against their eager twins",
    }


STUDIES["nondet_nested"] = {
    **STUDIES["nondet"],
    "stages": {
        "t6_ndn": nested_stage(6, 20261231),
        "t2_ndn": nested_stage(2, 20261232),
        "t1_ndn": nested_stage(1, 20261233),
    },
}
STUDIES["q025_nested"] = {
    **STUDIES["q025"],
    "stages": {
        "t1_qn": nested_stage(1, 20261234),
        "t2_qn": nested_stage(2, 20261235),
    },
}


def stages_of(study="pareto"):
    return {**STUDIES, **COMBINED}[study]["stages"]


def find_stage(name):
    """(study, stage dict) of a stage name; names are unique over studies"""
    for study, spec in STUDIES.items():
        if name in spec["stages"]:
            return study, spec["stages"][name]
    raise KeyError(name)


def planned_launches(launches=DEFAULT_LAUNCHES, stages=None, study="pareto"):
    """
    Flat list of (stage, steps, variant, launches) the study should contain.
    """
    all_stages = stages_of(study)
    rows = []
    for name in stages or list(all_stages):
        stage = all_stages[name]
        for variant in stage["variants"]:
            rows.append((name, stage["steps"], variant, launches))
    return rows


def design(launches=DEFAULT_LAUNCHES, study="pareto"):
    """The whole design as a JSON-able dict, with a content hash"""
    spec = STUDIES[study]
    body = {
        "width": spec["width"],
        "measured_updates_per_launch": MEASURED,
        "warmup_updates_per_launch": 5,
        "launches_per_variant": launches,
        "confidence": CONFIDENCE,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "precision_target_relative_half_width": PRECISION_TARGET,
        "analysis_seed": ANALYSIS_SEED,
        "stages": spec["stages"],
    }
    if study != "pareto":  # the first study keeps its original hash
        body["study"] = study
        body["runner_flags"] = spec["runner_flags"]
    text = json.dumps(body, sort_keys=True)
    return {**body, "sha256": hashlib.sha256(text.encode()).hexdigest()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--study", default="pareto", choices=list(STUDIES))
    parser.add_argument("--launches", type=int, default=None)
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--variants", metavar="STAGE", help="print variants")
    what.add_argument("--steps", metavar="STAGE", help="print rollout length")
    what.add_argument(
        "--seed", metavar="STAGE", help="print the run-order seed"
    )
    what.add_argument("--stages", action="store_true", help="print stage names")
    what.add_argument("--dump", action="store_true", help="print design JSON")
    what.add_argument("--width", action="store_true", help="print the width")
    what.add_argument(
        "--runner_flags", action="store_true", help="print runner flags"
    )
    what.add_argument(
        "--default_launches", action="store_true", help="print launches"
    )
    what.add_argument("--timeout", action="store_true", help="print timeout")
    args = parser.parse_args(argv)
    spec = STUDIES[args.study]
    launches = args.launches or spec["launches"]
    if args.variants:
        print(" ".join(stages_of(args.study)[args.variants]["variants"]))
    elif args.steps:
        print(stages_of(args.study)[args.steps]["steps"])
    elif args.seed:
        print(stages_of(args.study)[args.seed]["seed"])
    elif args.stages:
        print(" ".join(stages_of(args.study)))
    elif args.width:
        print(spec["width"])
    elif args.runner_flags:
        print(spec["runner_flags"])
    elif args.default_launches:
        print(spec["launches"])
    elif args.timeout:
        print(spec["timeout"])
    else:
        print(json.dumps(design(launches, args.study), indent=2))


if __name__ == "__main__":
    main()

# For one table and plot (pareto_collect.py --study), not for running: each
# compiled study with its add-on. `off`, `internal+compile` and the nested
# eager variants have launches in both sessions and are pooled.
COMBINED = {
    f"{data}_compiled": {
        **STUDIES[data],
        "stages": {
            **STUDIES[f"{data}_fixed"]["stages"],
            **STUDIES[f"{data}_nested"]["stages"],
        },
    }
    for data in ("nondet", "q025")
}
