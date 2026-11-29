"""The command line.

    gwsl run GW150914 --seeds 1 2 3 --out results       analyse an event and save the runs
    gwsl cards results                                  write the cards of a folder of results
    gwsl publish results --repo-id <namespace>/<name>   add the runs to a dataset on Hugging Face, remaking their cards
"""
import argparse
import shlex
import sys

from .data import REVISION
from .run import analyse, save
from .rungs import RUNGS, TOP


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gwsl", description="Rapid parameter estimation for gravitational-wave signals.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="analyse events from the dataset, or from local folders with the same layout")
    run.add_argument("events", nargs="+", help="event names (e.g. GW150914) or folders with the layout of an event in the dataset")
    run.add_argument("--rung", choices=[k.removeprefix("rung") for k in RUNGS], default=TOP.removeprefix("rung"),
                     help=f"the rung of the ladder (default {TOP.removeprefix('rung')}, the top)")
    run.add_argument("--seeds", nargs="+", type=int, default=[1], help="random seeds, one run each (default 1)")
    run.add_argument("--out", default="results", help="folder for the results (default ./results)")
    run.add_argument("--revision", default=REVISION, help=f"revision of the dataset (default {REVISION})")
    run.add_argument("--n-live", type=int, default=2000)
    run.add_argument("--n-delete", type=int, default=200)
    run.add_argument("--n-inner-per-dim", type=int, default=10)
    cards = commands.add_parser("cards", help="write the cards of a folder of results")
    cards.add_argument("root", nargs="?", default="results", help="the folder of results (default ./results)")
    cards.add_argument("--repo-id", help="the Hugging Face dataset the folder is published to, for the cards")
    publish = commands.add_parser("publish", help="add the runs in a folder to a dataset on Hugging Face and remake their cards")
    publish.add_argument("root", nargs="?", default="results", help="the folder of results (default ./results)")
    publish.add_argument("--repo-id", required=True, help="the Hugging Face dataset, e.g. speed-limits/gw-speed-limit-ladder")
    publish.add_argument("--message", help="the commit message")
    args = parser.parse_args(argv)
    if args.command in ("cards", "publish"):
        from . import cards as c

        log = lambda m: print(m, flush=True)
        if args.command == "cards":
            c.build(args.root, args.repo_id, log=log)
        else:
            print(c.publish(args.root, args.repo_id, message=args.message, log=log), flush=True)
        return
    for event in args.events:
        for seed in args.seeds:
            result, info = analyse(event, seed, f"rung{args.rung}", args.revision, log=lambda m: print(m, flush=True),
                                   n_live=args.n_live, n_delete=args.n_delete, n_inner_per_dim=args.n_inner_per_dim)
            info["command"] = shlex.join(["gwsl", *(sys.argv[1:] if argv is None else argv)])
            path = save(result, info, args.out)
            print(f"{info['event']} seed {seed}: ln Z = {result.log_evidence:.2f} +/- {result.log_evidence_error:.2f}, "
                  f"{result.n_iterations} iterations, {info['time_total']:.0f} s in total -> {path}", flush=True)


if __name__ == "__main__":
    main()
