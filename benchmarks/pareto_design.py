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


def planned_launches(launches=DEFAULT_LAUNCHES, stages=None):
    """
    Flat list of (stage, steps, variant, launches) the study should contain.
    """
    rows = []
    for name in stages or DEFAULT_STAGES:
        stage = STAGES[name]
        for variant in stage["variants"]:
            rows.append((name, stage["steps"], variant, launches))
    return rows


def design(launches=DEFAULT_LAUNCHES):
    """The whole design as a JSON-able dict, with a content hash"""
    body = {
        "width": WIDTH,
        "measured_updates_per_launch": MEASURED,
        "warmup_updates_per_launch": 5,
        "launches_per_variant": launches,
        "confidence": CONFIDENCE,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "precision_target_relative_half_width": PRECISION_TARGET,
        "analysis_seed": ANALYSIS_SEED,
        "stages": STAGES,
    }
    text = json.dumps(body, sort_keys=True)
    return {**body, "sha256": hashlib.sha256(text.encode()).hexdigest()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--launches", type=int, default=DEFAULT_LAUNCHES)
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--variants", metavar="STAGE", help="print variants")
    what.add_argument("--steps", metavar="STAGE", help="print rollout length")
    what.add_argument("--seed", metavar="STAGE", help="print the run-order seed")
    what.add_argument("--stages", action="store_true", help="print stage names")
    what.add_argument("--dump", action="store_true", help="print design JSON")
    args = parser.parse_args(argv)
    if args.variants:
        print(" ".join(STAGES[args.variants]["variants"]))
    elif args.steps:
        print(STAGES[args.steps]["steps"])
    elif args.seed:
        print(STAGES[args.seed]["seed"])
    elif args.stages:
        print(" ".join(DEFAULT_STAGES))
    else:
        print(json.dumps(design(args.launches), indent=2))


if __name__ == "__main__":
    main()
