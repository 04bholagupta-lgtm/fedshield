"""Command-line interface: ``fedshield run | sweep | privacy``."""

from __future__ import annotations

import argparse
import json
import sys

from .aggregators import AGGREGATORS
from .attacks import ATTACKS


def _cmd_run(args: argparse.Namespace) -> int:
    from .simulation import ExperimentConfig, run_experiment

    cfg = {}
    if args.config:
        with open(args.config, encoding="utf-8") as fh:
            cfg = json.load(fh)
    for field in ("dataset", "data_dir", "train_subset", "num_clients", "num_byzantine", "clients_per_round",
                  "rounds", "local_steps", "batch_size", "lr", "aggregator", "attack", "dirichlet_alpha",
                  "partition", "noise_multiplier", "target_epsilon", "clip_norm", "delta", "seed", "eval_every"):
        val = getattr(args, field)
        if val is not None:
            cfg[field] = val
    if args.hidden is not None:
        cfg["hidden"] = [int(h) for h in args.hidden.split(",") if h]
    if args.dp:
        cfg["dp"] = True
    result = run_experiment(ExperimentConfig.from_dict(cfg), log=None if args.quiet else
                            (lambda msg: print(msg, file=sys.stderr, flush=True)))
    summary = {k: result[k] for k in ("final_acc", "final_loss", "epsilon", "noise_multiplier",
                                      "diverged", "num_params", "runtime_sec")}
    if "detection" in result:
        summary["detection"] = result["detection"]
    print(json.dumps(summary, indent=2))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
    return 0


def _cmd_sweep(args: argparse.Namespace) -> int:
    from .sweep import run_sweep

    with open(args.spec, encoding="utf-8") as fh:
        spec = json.load(fh)
    run_sweep(spec, args.output, workers=args.workers, quiet=args.quiet)
    return 0


def _cmd_privacy(args: argparse.Namespace) -> int:
    from .privacy import calibrate_noise_multiplier, compute_epsilon

    if args.sigma is not None:
        eps = compute_epsilon(args.q, args.sigma, args.steps, args.delta)
        print(json.dumps({"q": args.q, "noise_multiplier": args.sigma, "steps": args.steps,
                          "delta": args.delta, "epsilon": eps}, indent=2))
    elif args.target_epsilon is not None:
        sigma = calibrate_noise_multiplier(args.target_epsilon, args.delta, args.q, args.steps)
        print(json.dumps({"q": args.q, "steps": args.steps, "delta": args.delta,
                          "target_epsilon": args.target_epsilon, "noise_multiplier": sigma}, indent=2))
    else:
        print("give --sigma or --target-epsilon", file=sys.stderr)
        return 2
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fedshield", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="run one federated experiment")
    r.add_argument("--config", help="JSON file with ExperimentConfig fields (CLI flags override)")
    r.add_argument("--dataset", choices=["synthetic", "fashion_mnist", "mnist"])
    r.add_argument("--data-dir", dest="data_dir")
    r.add_argument("--train-subset", dest="train_subset", type=int)
    r.add_argument("--partition", choices=["dirichlet", "iid"])
    r.add_argument("--dirichlet-alpha", dest="dirichlet_alpha", type=float)
    r.add_argument("--hidden", help="comma-separated hidden sizes, e.g. 64 or 128,64 ('' = linear)")
    r.add_argument("--num-clients", dest="num_clients", type=int)
    r.add_argument("--num-byzantine", dest="num_byzantine", type=int)
    r.add_argument("--clients-per-round", dest="clients_per_round", type=int)
    r.add_argument("--rounds", type=int)
    r.add_argument("--local-steps", dest="local_steps", type=int)
    r.add_argument("--batch-size", dest="batch_size", type=int)
    r.add_argument("--lr", type=float)
    r.add_argument("--aggregator", help=f"[ncf+][bucketS+]<base>, base in {sorted(AGGREGATORS)}")
    r.add_argument("--attack", help=f"one of {sorted(ATTACKS)}, optionally suffixed '+mimic'")
    r.add_argument("--dp", action="store_true", help="enable client-side DP-SGD")
    r.add_argument("--noise-multiplier", dest="noise_multiplier", type=float)
    r.add_argument("--target-epsilon", dest="target_epsilon", type=float)
    r.add_argument("--clip-norm", dest="clip_norm", type=float)
    r.add_argument("--delta", type=float)
    r.add_argument("--eval-every", dest="eval_every", type=int)
    r.add_argument("--seed", type=int)
    r.add_argument("--output", help="write the full result JSON here")
    r.add_argument("--quiet", action="store_true")
    r.set_defaults(func=_cmd_run)

    s = sub.add_parser("sweep", help="run a resumable grid of experiments in parallel")
    s.add_argument("spec", help="sweep spec JSON")
    s.add_argument("--output", required=True, help="results JSON-lines file (appended / resumed)")
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--quiet", action="store_true")
    s.set_defaults(func=_cmd_sweep)

    a = sub.add_parser("privacy", help="RDP accountant: epsilon for sigma, or sigma for a target epsilon")
    a.add_argument("--q", type=float, required=True, help="Poisson sampling rate")
    a.add_argument("--steps", type=int, required=True)
    a.add_argument("--delta", type=float, default=1e-5)
    a.add_argument("--sigma", type=float)
    a.add_argument("--target-epsilon", dest="target_epsilon", type=float)
    a.set_defaults(func=_cmd_privacy)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
