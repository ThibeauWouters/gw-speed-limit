"""The command line: ``gwsl run GW150914 --seeds 1 2 3 --out results``."""
import argparse
import shlex
import sys

from .data import REVISION
from .run import RUNG, analyse, save

RUNGS = {"1": RUNG}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gwsl", description="Rapid parameter estimation for gravitational-wave signals.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="analyse events from the dataset, or from local folders with the same layout")
    run.add_argument("events", nargs="+", help="event names (e.g. GW150914) or folders with the layout of an event in the dataset")
    run.add_argument("--rung", choices=sorted(RUNGS), default="1", help="the rung of the ladder (default 1)")
    run.add_argument("--seeds", nargs="+", type=int, default=[1], help="random seeds, one run each (default 1)")
    run.add_argument("--out", default="results", help="folder for the results (default ./results)")
    run.add_argument("--revision", default=REVISION, help=f"revision of the dataset (default {REVISION})")
    run.add_argument("--n-live", type=int, default=2000)
    run.add_argument("--n-delete", type=int, default=200)
    run.add_argument("--n-inner-per-dim", type=int, default=10)
    args = parser.parse_args(argv)
    for event in args.events:
        for seed in args.seeds:
            result, info = analyse(event, seed, args.revision, log=lambda m: print(m, flush=True), n_live=args.n_live,
                                   n_delete=args.n_delete, n_inner_per_dim=args.n_inner_per_dim)
            info["command"] = shlex.join(["gwsl", *(sys.argv[1:] if argv is None else argv)])
            path = save(result, info, args.out)
            print(f"{info['event']} seed {seed}: ln Z = {result.log_evidence:.2f} +/- {result.log_evidence_error:.2f}, "
                  f"{result.n_iterations} iterations, {result.time_sampling:.0f} s sampling -> {path}", flush=True)


if __name__ == "__main__":
    main()
