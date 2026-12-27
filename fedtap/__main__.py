"""FedTAP: Temporal Trust Modeling for Robust Federated Learning"""

import argparse
import json
from pathlib import Path

from fedtap.benchmarks import datasets
from fedtap.experiments.protocol import (
    ABLATIONS,
    ATTACKS,
    CLASSES,
    DEFENSES,
    SEEDS,
    STUDIES,
    Experiment,
    matrix,
)
from fedtap.experiments.schedule import Schedule


def main(argv=None):
    parser = argparse.ArgumentParser(prog="fedtap", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    data = sub.add_parser("data", help="Verify or download benchmark datasets")
    datasets.add_arguments(data)
    grid = sub.add_parser("matrix", help="List experiment configurations as JSON Lines")
    grid.add_argument(
        "--study",
        choices=STUDIES,
        default="all",
        help="Include shared controls in the selected study",
    )
    for name in ("plan", "run"):
        cmd = sub.add_parser(
            name,
            help="Inspect a configuration"
            if name == "plan"
            else "Run one local experiment",
        )
        for key, options in (
            ("dataset", CLASSES),
            ("defense", DEFENSES),
            ("attack", ATTACKS),
            ("variant", ABLATIONS),
            ("alpha", (0.1, 0.5, 1.0)),
            ("seed", SEEDS),
        ):
            cmd.add_argument(
                "--" + key,
                choices=options,
                type=type(getattr(Experiment, key)),
                default=getattr(Experiment, key),
            )
        source = cmd.add_mutually_exclusive_group()
        source.add_argument(
            "--schedule",
            type=Path,
            help="JSON budgets by attack, using the fields of fedtap.Schedule",
        )
        source.add_argument(
            "--smoke",
            action="store_true",
            help="Two short rounds with real data, excluded from summaries",
        )
        if name == "run":
            cmd.add_argument("--data", type=Path, default=Path("data"))
            cmd.add_argument("--output", type=Path, default=Path("outputs"))
            cmd.add_argument(
                "--resume",
                action="store_true",
                help="Resume this local run at its last verified checkpoint",
            )
            cmd.add_argument(
                "--checkpoint-every",
                type=int,
                default=10,
                help="Save progress every N rounds",
            )
            cmd.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    plotter = sub.add_parser("plot", help="Plot one verified run")
    plotter.add_argument("folder", type=Path)
    plotter.add_argument("--round", type=int)
    summary = sub.add_parser(
        "summarize", help="Summarize a matched group of three completed runs"
    )
    summary.add_argument("folders", nargs=3, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.cmd == "data":
            datasets.execute(args, data)
        elif args.cmd == "matrix":
            for exp in matrix(args.study):
                print(json.dumps(dict(path=exp.path, **vars(exp))))
        elif args.cmd == "plot":
            from fedtap.experiments.plots import plot

            print(plot(args.folder, args.round))
        elif args.cmd == "summarize":
            from fedtap.experiments.records import summarize

            print(json.dumps(summarize(args.folders), indent=2))
        else:
            exp = Experiment(
                **{k: getattr(args, k) for k in Experiment.__dataclass_fields__}
            )
            schedule = (
                Schedule.load(args.schedule, exp.attack) if args.schedule else None
            )
            if args.cmd == "plan":
                print(
                    json.dumps(dict(path=exp.path, **exp.settings(schedule)), indent=2)
                )
            else:
                from fedtap.simulation.trainer import run

                print(
                    run(
                        exp,
                        args.data,
                        args.output,
                        args.device,
                        schedule=schedule,
                        resume=args.resume,
                        checkpoint_every=args.checkpoint_every,
                    )
                )
    except (
        ValueError,
        FileExistsError,
        FileNotFoundError,
        KeyError,
        RuntimeError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
