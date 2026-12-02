"""The command line.

    gwsl run GW150914 --seeds 1 2 3 --out results       analyse an event and save the runs
    gwsl cards results                                  write the cards of a folder of results
    gwsl publish results --repo-id <namespace>/<name>   add the runs to a dataset on Hugging Face, remaking their cards
    gwsl pp GW150914 --n 100 --out results              draw a set of injections, analyse them and score the P-P test
    gwsl catalogue --class BBH --out results            analyse every event of a class in one process (resumable)
    gwsl catalogue --preset default --waveform IMRPhenomXPHM-SpinTaylor --out results     the catalogue's settings
    gwsl reweight results                               reweight the runs of a catalogue to the exact likelihood (CPU)
"""
import argparse
import json
import shlex
import sys
from pathlib import Path

from .data import REVISION
from .run import Stream, analyse, save
from .rungs import RUNGS, TOP

HIGH_PRECISION = ("IMRPhenomXPHM-SpinTaylor: the end of the inspiral angles from LAL's own integration of the end "
                  "of the inspiral, past the root of its energy test, rather than from the last time sample before "
                  "that root, as the reference code has it (spintaylor_end 'lal'; up to ten times slower for heavy "
                  "sources)")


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
    run.add_argument("--waveform", choices=["IMRPhenomD", "IMRPhenomD_NRTidalv2", "IMRPhenomXPHM",
                                                 "IMRPhenomXPHM-SpinTaylor"],
                     help="the waveform model (default: that of the class of the event)")
    run.add_argument("--n-live", type=int, help="live points (default: that of the rung and waveform)")
    run.add_argument("--n-delete", type=int, help="points replaced per iteration (default: that of the rung and waveform)")
    run.add_argument("--n-inner-per-dim", type=int, help="slice steps per new point and dimension (rungs 1 to 4)")
    run.add_argument("--n-steps", type=int, help="differential-evolution moves per new point (from rung 5 on)")
    run.add_argument("--high-precision", action="store_true", help=HIGH_PRECISION)
    cards = commands.add_parser("cards", help="write the cards of a folder of results")
    cards.add_argument("root", nargs="?", default="results", help="the folder of results (default ./results)")
    cards.add_argument("--repo-id", help="the Hugging Face dataset the folder is published to, for the cards")
    publish = commands.add_parser("publish", help="add the runs in a folder to a dataset on Hugging Face and remake their cards")
    publish.add_argument("root", nargs="?", default="results", help="the folder of results (default ./results)")
    publish.add_argument("--repo-id", required=True, help="the Hugging Face dataset, e.g. speed-limits/gw-speed-limit-ladder")
    publish.add_argument("--message", help="the commit message")
    pp = commands.add_parser("pp", help="the P-P test: draw a set of injections for an event, analyse them and score them")
    pp.add_argument("event", help="the event whose settings the injections take (e.g. GW150914)")
    pp.add_argument("--n", type=int, default=100, help="the number of injections in the set (default 100)")
    pp.add_argument("--rung", choices=[k.removeprefix("rung") for k in RUNGS], default=TOP.removeprefix("rung"))
    pp.add_argument("--out", default="results", help="folder for the results (default ./results)")
    pp.add_argument("--only", nargs="+", type=int, help="analyse only these injections of the set (e.g. 0 1 2)")
    pp.add_argument("--score-only", action="store_true", help="only score the injections analysed so far")
    catalogue = commands.add_parser("catalogue", help="analyse every event of a class of the dataset in one process, "
                                    "skipping those already saved (see gwsl.catalogue)")
    catalogue.add_argument("--class", dest="kind", default="BBH", choices=["BBH", "NSBH", "BNS"],
                           help="the class of the events (default BBH)")
    catalogue.add_argument("--events", nargs="+", help="only these events of the class")
    catalogue.add_argument("--rung", choices=[k.removeprefix("rung") for k in RUNGS], default=TOP.removeprefix("rung"))
    catalogue.add_argument("--waveform", choices=["IMRPhenomD", "IMRPhenomD_NRTidalv2", "IMRPhenomXPHM",
                                                  "IMRPhenomXPHM-SpinTaylor"],
                           help="the waveform model (default: that of the class of each event)")
    catalogue.add_argument("--seed", type=int, default=1, help="the random seed of every run (default 1)")
    catalogue.add_argument("--preset", choices=["default", "escalated"],
                           help="the settings of a catalogue run (gwsl.catalogue.PRESETS), which the options below "
                           "override")
    catalogue.add_argument("--mc-prior", choices=["search", "lvk", "auto"],
                           help="the chirp-mass prior: from the search (the default without a preset), the LVK range, "
                           "or auto (the LVK range where the event has an LVK prior, else the search's)")
    catalogue.add_argument("--sampler", help="settings of the sampler of the precessing stages as JSON, e.g. "
                           "'{\"n_candidates\": 8, \"adapt\": null}' (see gwsl.kernels.latent_nested_sampling)")
    catalogue.add_argument("--no-pilot", action="store_true", help="the precessing stages before the last run with the "
                           "settings of the last (no pilot)")
    catalogue.add_argument("--n-live", type=int, help="live points of the last stage (default: that of the rung)")
    catalogue.add_argument("--n-delete", type=int, help="points replaced per iteration in the last stage (default: "
                           "that of the rung)")
    catalogue.add_argument("--high-precision", action="store_true", help=HIGH_PRECISION)
    catalogue.add_argument("--epsilon", type=float, help="the phase tolerance of the bins of a precessing waveform "
                           "(default: that of the rung, see gwsl.rungs.PRECESSING)")
    catalogue.add_argument("--out", default="results", help="folder for the results (default ./results)")
    catalogue.add_argument("--revision", default=REVISION, help=f"revision of the dataset (default {REVISION})")
    reweight = commands.add_parser("reweight", help="reweight the runs of a catalogue folder to the exact likelihood, "
                                   "on the CPU, skipping those already done (see gwsl.reweight)")
    reweight.add_argument("folder", help="the folder of the catalogue (with catalogue.json)")
    reweight.add_argument("--events", nargs="+", help="only these events (full or short names)")
    reweight.add_argument("--n-draws", type=int, default=5000, help="equal-weight draws of each posterior (default 5000)")
    reweight.add_argument("--high-precision", action="store_true", help=HIGH_PRECISION + " (default: that of each run)")
    args = parser.parse_args(argv)
    if args.command == "reweight":
        from .reweight import reweight_catalogue

        out = reweight_catalogue(args.folder, args.events, args.n_draws, log=lambda m: print(m, flush=True),
                                 spintaylor_end="lal" if args.high_precision else None)
        print(f"{len(out)} events -> {Path(args.folder) / 'exact.json'}", flush=True)
        return
    if args.command == "catalogue":
        from .catalogue import PRESETS, run_catalogue

        preset = PRESETS[args.preset] if args.preset else {"mc_prior": "search", "settings": {}}
        settings = dict(preset["settings"])
        settings.update({k: getattr(args, k) for k in ("n_live", "n_delete", "epsilon") if getattr(args, k) is not None})
        if args.sampler:
            settings.update(json.loads(args.sampler))
        if args.no_pilot:
            settings["pilot"] = False
        if args.high_precision:
            settings["spintaylor_end"] = "lal"
        record = run_catalogue(args.out, args.kind, args.waveform, f"rung{args.rung}", args.seed, args.events,
                               args.revision, log=lambda m: print(m, flush=True), mc_prior=args.mc_prior or preset["mc_prior"], **settings)
        p = record["processes"][-1]
        print(f"{len(p['events'])} events in this process: start-up {p['time_startup']:.1f} s, "
              f"{p['time_process']:.1f} s in total -> {Path(args.out) / 'catalogue.json'}", flush=True)
        return
    if args.command == "pp":
        _pp(args)
        return
    if args.command in ("cards", "publish"):
        from . import cards as c

        log = lambda m: print(m, flush=True)
        if args.command == "cards":
            c.build(args.root, args.repo_id, log=log)
        else:
            print(c.publish(args.root, args.repo_id, message=args.message, log=log), flush=True)
        return
    stream = Stream()                   # the events run in this process, reusing what the first compiled
    for event in args.events:
        for seed in args.seeds:
            clock = stream.event()
            sampler = {k: getattr(args, k) for k in ("n_live", "n_delete", "n_inner_per_dim", "n_steps")
                       if getattr(args, k)}
            if args.high_precision:
                sampler["spintaylor_end"] = "lal"
            result, info = analyse(event, seed, f"rung{args.rung}", args.revision, log=lambda m: print(m, flush=True),
                                   waveform=args.waveform, **sampler)
            info["command"] = shlex.join(["gwsl", *(sys.argv[1:] if argv is None else argv)])
            path = save(result, info, args.out, clock=clock)
            print(f"{info['event']} seed {seed}: ln Z = {result.log_evidence:.2f} +/- {result.log_evidence_error:.2f}, "
                  f"{result.n_iterations} iterations, {info['time_total']:.2f} s analysis, {info['time_wall']:.2f} s "
                  f"wall, {info['n_jax_compiles']} compilations -> {path}", flush=True)
    summary = stream.summary()
    print(f"{len(summary['events'])} runs: start-up {summary['time_startup']:.1f} s, "
          f"{summary['time_process']:.1f} s in total", flush=True)


def _pp(args):
    from . import pp
    from .run import WAVEFORM, folder, get_event, hardware

    log = lambda m: print(m, flush=True)
    event, _ = get_event(args.event)
    rung = f"rung{args.rung}"
    if not args.score_only:
        if not (Path(args.out) / event.name / WAVEFORM / "injections.json").exists():
            log(f"set: {pp.make_set(event, args.n, args.out, log=log)}")
        pp.run_set(event, args.out, rung, only=args.only, log=log)
    root = folder(args.out, event.name, 1, WAVEFORM, rung, hardware()["label"]).parent
    result = pp.score(root)
    log(f"{result['n']} injections: combined p = {result['p_combined']:.3f} "
        f"({'passed' if result['passed'] else 'failed'}) -> {root / 'pp.json'}")


if __name__ == "__main__":
    main()
