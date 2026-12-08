"""Commands for generating data, running experiments, and building figures."""

import argparse
from pathlib import Path

from .datasets import CASES, PAPER_CASES, generate_dataset
from .experiment import METHODS, PROTOCOLS, run_experiments
from .verify import verify_artifacts

STUDIES = ("sensitivity", "convergence", "scalability")


def _alpha(value):
    alpha = float(value)
    if not 0 < alpha < 1:
        raise argparse.ArgumentTypeError("Alpha must be in (0, 1)")
    return alpha


def _positive(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return parsed


def _unique(values):
    return list(dict.fromkeys(values)) if values is not None else None


def build_parser():
    parser = argparse.ArgumentParser(prog="caecp", description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="repository root containing data/, configs/, reference/")
    command = parser.add_subparsers(dest="command", required=True)

    generate = command.add_parser("generate", help="generate a seeded CPM or NPM sample")
    generate.add_argument("--dataset", choices=PAPER_CASES, required=True)
    generate.add_argument("--samples", type=_positive, default=30000)
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--out", type=Path, required=True, help="destination CSV")

    run = command.add_parser("run", help="run the synthetic comparisons with fold-median PRV")
    run.add_argument("--dataset", choices=CASES, nargs="+", default=list(PAPER_CASES))
    run.add_argument("--method", choices=METHODS, nargs="+", default=list(METHODS))
    run.add_argument("--alpha", nargs="+", type=_alpha)
    run.add_argument("--fold", nargs="+", type=int, help="optional zero-based test fold IDs")
    run.add_argument("--geometry-fold", type=int, default=4, help="save first eight regions of this fold at alpha=0.10")
    run.add_argument("--mvcs-source", type=Path, help="upstream MVCS checkout (or its code/ folder)")
    run.add_argument("--out", type=Path, required=True, help="new output directory")

    studies = command.add_parser("studies", help="rerun the experiments for Figures 8–12")
    studies.add_argument("--study", choices=STUDIES, nargs="+", default=list(STUDIES))
    studies.add_argument("--out", type=Path, required=True, help="new output directory")

    for train in (run, studies):
        train.add_argument("--protocol", choices=PROTOCOLS, default="paper")
        train.add_argument("--quick", action="store_true", help="use the small smoke-test settings")
        train.add_argument("--threads", type=_positive, default=1)

    figures = command.add_parser("figures", help="render the figures from reference values or a run")
    figures.add_argument("--source", choices=("reference", "run"), default="reference")
    figures.add_argument("--numbers", nargs="+", choices=range(4, 13), type=int, default=list(range(4, 13)))
    figures.add_argument("--run", type=Path, default=Path("outputs/paper"))
    figures.add_argument("--studies", type=Path, default=Path("outputs/studies"))
    figures.add_argument("--out", type=Path, required=True)

    verify = command.add_parser("verify", help="check reference inputs and optionally a completed run")
    verify.add_argument("--run", type=Path)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.command == "generate":
        generate_dataset(args.dataset, args.samples, args.seed, args.out)
        print(args.out)
        return
    if args.command == "verify":
        verify_artifacts(root, args.run)
        return
    if args.command == "figures":
        from .figures import render_figures

        render_figures(root, args.out, _unique(args.numbers), args.source, args.run, args.studies)
        return

    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        if args.command == "studies":
            from .studies import run_studies

            run_studies(root, args.out, _unique(args.study), args.protocol, args.quick, args.threads)
        else:
            run_experiments(
                root, args.out, _unique(args.dataset), _unique(args.method), _unique(args.alpha),
                _unique(args.fold), args.protocol, args.quick, args.threads, args.geometry_fold,
                args.mvcs_source or root / "external" / "MVCS",
            )
