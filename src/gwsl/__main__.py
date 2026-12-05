"""The command line.

    gwsl run GW150914 --seeds 1 2 3 --out results       analyse an event and save the runs
    gwsl ladder --out results                           run the standard ladder of every waveform (resumable)
    gwsl cards results                                  write the cards of a folder of results
    gwsl publish results --repo-id <namespace>/<name>   add the runs to a dataset on Hugging Face, remaking their cards
    gwsl pp GW150914 --n 100 --out results              draw a set of injections, analyse them and score the P-P test
    gwsl catalogue --class BBH --out results            analyse every event of a class in one process (resumable)
    gwsl catalogue compare|escalate|summarise ...       the workflow of a catalogue (see gwsl.workflow)
    gwsl catalogue publish cat --repo-id <namespace>/<name>   add a catalogue's runs to a dataset (see gwsl.release)
    gwsl catalogue remake --repo-id <namespace>/<name>        make every card of a catalogue's dataset again
    gwsl catalogue --preset default --waveform IMRPhenomXPHM-SpinTaylor --out results     the catalogue's settings
    gwsl reweight results                               reweight the runs of a catalogue to the exact likelihood (CPU)
    gwsl estimate <run>/result.json                     estimate the time of the same run on this device (see gwsl.estimate)
"""
import argparse
import json
import shlex
import sys
from pathlib import Path

from .data import REVISION, WINDOW_POWERS, command_window_power, set_window_power
from .run import Stream, analyse, save
from .rungs import RUNGS, TOP

WAVEFORMS = ["IMRPhenomD", "IMRPhenomD_NRTidalv2", "IMRPhenomXPHM", "IMRPhenomXPHM-SpinTaylor"]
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
    run.add_argument("--waveform", choices=WAVEFORMS,
                     help="the waveform model (default: that of the class of the event)")
    run.add_argument("--n-live", type=int, help="live points (default: that of the rung and waveform)")
    run.add_argument("--n-delete", type=int, help="points replaced per iteration (default: that of the rung and waveform)")
    run.add_argument("--n-inner-per-dim", type=int, help="slice steps per new point and dimension (rungs 1 to 4)")
    run.add_argument("--n-steps", type=int, help="differential-evolution moves per new point (from rung 5 on)")
    run.add_argument("--high-precision", action="store_true", help=HIGH_PRECISION)
    ladder = commands.add_parser("ladder", help="run the standard ladder of each waveform model in order, skipping the "
                                 "runs already saved (see gwsl.ladder)")
    ladder.add_argument("--waveform", nargs="+", choices=WAVEFORMS, help="only these waveform models (default all)")
    ladder.add_argument("--rungs", nargs="+", type=int, help="only these rungs (default the standard set)")
    ladder.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3], help="random seeds (default 1 2 3)")
    ladder.add_argument("--out", default="results", help="folder for the results (default ./results)")
    ladder.add_argument("--revision", default=REVISION, help=f"revision of the dataset (default {REVISION})")
    ladder.add_argument("--n-live", type=int, help="live points of every run (default: that of the rung and waveform)")
    ladder.add_argument("--n-delete", type=int, help="points replaced per iteration (default: that of the rung)")
    ladder.add_argument("--dry-run", action="store_true", help="list the runs, with their time on an RTX 4500 Ada")
    cards = commands.add_parser("cards", help="write the cards of a folder of results")
    cards.add_argument("root", nargs="?", default="results", help="the folder of results (default ./results)")
    cards.add_argument("--repo-id", help="the Hugging Face dataset the folder is published to, for the cards")
    cards.add_argument("--reference", choices=["rung", "lvk"], default="rung",
                       help="the grey reference of each card: the previous rung (default) or the LVK posterior")
    cards.add_argument("--jobs", type=int, default=1, help="make the cards in this many processes")
    cards.add_argument("--title", help="the title of the folder's README (default: the ladder)")
    cards.add_argument("--about", help="a Markdown file with the paragraph that says what the runs are")
    cards.add_argument("--notes", help="a Markdown file of notes for the end of the folder's README")
    cards.add_argument("--annotations", help="a JSON file of what a comparison made elsewhere says of the runs: "
                       "columns for runs.csv and warnings for the cards (see gwsl.cards.build)")
    publish = commands.add_parser("publish", help="add the runs in a folder to a dataset on Hugging Face and remake their cards")
    publish.add_argument("root", nargs="?", default="results", help="the folder of results (default ./results)")
    publish.add_argument("--repo-id", required=True, help="the Hugging Face dataset, e.g. speed-limits/gw-speed-limit-ladder")
    publish.add_argument("--message", help="the commit message")
    pp = commands.add_parser("pp", help="the P-P test: draw a set of injections for an event, analyse them and score them")
    pp.add_argument("event", help="the event whose settings the injections take (e.g. GW150914)")
    pp.add_argument("--n", type=int, default=100, help="the number of injections in the set (default 100)")
    pp.add_argument("--rung", choices=[k.removeprefix("rung") for k in RUNGS], default=TOP.removeprefix("rung"))
    pp.add_argument("--out", default="results", help="folder for the results (default ./results)")
    pp.add_argument("--waveform", choices=WAVEFORMS, help="the waveform model of the injections and the analysis "
                                                          "(default: that of the class of the event)")
    pp.add_argument("--only", nargs="+", type=int, help="analyse only these injections of the set (e.g. 0 1 2)")
    pp.add_argument("--score-only", action="store_true", help="only score the injections analysed so far")
    catalogue_parser = commands.add_parser("catalogue", help="a catalogue: run every event of a class, compare the "
                                           "runs with the LVK, escalate, summarise (see gwsl.workflow)")
    actions = catalogue_parser.add_subparsers(dest="action", required=True)
    catalogue = actions.add_parser("run", help="analyse every event of a class of the dataset in one process, "
                                   "skipping those already saved (see gwsl.catalogue); the default action")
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
    compare = actions.add_parser("compare", help="compare the runs of a catalogue folder (reweighted) with the LVK "
                                 "posteriors -> <folder>/comparison.json (see gwsl.compare)")
    compare.add_argument("folder", help="the folder of the catalogue (with catalogue.json and exact.json)")
    compare.add_argument("--events", nargs="+", help="only these events")
    compare.add_argument("--root", default=".", help="the folder the catalogue was run from (the paths of its runs "
                         "are relative to it; default .)")
    compare.add_argument("--jobs", type=int, default=1, help="processes (default 1)")
    for name, text in (("escalate", "the events whose two seeds disagree -> <out>/escalate.txt"),
                       ("summarise", ("the summary of a catalogue: the seed pair, the escalation, the chosen runs and "
                                      "their flags -> <out>/summary_rows.json, escalation_rows.json, decisions.json, "
                                      "summary.md"))):
        action = actions.add_parser(name, help=text + " (see gwsl.workflow)")
        action.add_argument("folder", nargs="?", default=".", help="the root of the catalogue, with seed1, seed2 and "
                            "escalated/seed1, escalated/seed2 (default .)")
        action.add_argument("--seed1", help="the folder of seed 1 (default <folder>/seed1)")
        action.add_argument("--seed2", help="the folder of seed 2 (default <folder>/seed2)")
        action.add_argument("--escalated", nargs="*", help="folders of escalated runs, each with seed1 and seed2 "
                            "(default <folder>/escalated if it exists)")
        action.add_argument("--root", default=".", help="the folder the catalogue was run from (default .)")
        action.add_argument("--out", help="the folder for the summary (default <folder>)")
        action.add_argument("--title", default="Catalogue", help="the title of summary.md")
    release = actions.add_parser("publish", help="add the runs of a catalogue folder to a dataset on Hugging Face, "
                                 "remaking the cards, READMEs, runs.csv and hardware.csv (see gwsl.release)")
    release.add_argument("folder", help="the folder of the catalogue (seed<N>, escalated/seed<N>, <variant>/seed<N>, "
                         "each run, reweighted and compared)")
    release.add_argument("--repo-id", help="the Hugging Face dataset, e.g. speed-limits/catalogue")
    release.add_argument("--root", default=".", help="the folder the catalogue was run from (default .)")
    release.add_argument("--out", help="build the dataset's new files in this folder and commit nothing")
    release.add_argument("--jobs", type=int, default=1, help="make the cards in this many processes (default 1)")
    release.add_argument("--message", help="the commit message")
    release.add_argument("--reference", choices=["lvk", "rung"], default="lvk",
                         help="the grey reference of each card: the LVK posterior (default) or the previous rung")
    release.add_argument("--reference-hardware", help="the hardware label of the runs on the cards (default "
                         "rtx-4500-ada)")
    release.add_argument("--title", help="the title of the dataset's README (default: that of our catalogue)")
    release.add_argument("--about", help="a Markdown file with the paragraph that says what the runs are (default: "
                         "that of our catalogue)")
    release.add_argument("--notes", help="a Markdown file of notes for the end of the README (default: those of our "
                         "catalogue)")
    release.add_argument("--causes", help="a JSON file of the likely cause of the flags of each event, for the cards "
                         "(default: those of our catalogue)")
    release.add_argument("--reference-only", action="store_true", help="the cards show the runs on the reference "
                         "hardware only (default: those of every hardware, as our catalogue's settings have it)")
    remake = actions.add_parser("remake", help="make every card and README of a catalogue's dataset on Hugging Face "
                                "again from the dataset as it is, leaving its runs, runs.csv and hardware.csv as they "
                                "are (see gwsl.release.remake)")
    remake.add_argument("--repo-id", required=True, help="the Hugging Face dataset, e.g. speed-limits/catalogue")
    remake.add_argument("--out", help="build the files in this folder and commit nothing")
    remake.add_argument("--events", nargs="+", help="only the setups of these events, to check a remake (needs --out)")
    remake.add_argument("--jobs", type=int, default=1, help="make the cards in this many processes (default 1)")
    remake.add_argument("--message", help="the commit message")
    remake.add_argument("--reference", choices=["lvk", "rung"], default="lvk",
                        help="the grey reference of each card: the LVK posterior (default) or the previous rung")
    remake.add_argument("--reference-only", action="store_true", help="the cards show the runs on the reference "
                        "hardware only (default: those of every hardware, as our catalogue's settings have it)")
    reweight = commands.add_parser("reweight", help="reweight the runs of a catalogue folder to the exact likelihood, "
                                   "on the CPU, skipping those already done (see gwsl.reweight)")
    reweight.add_argument("folder", help="the folder of the catalogue (with catalogue.json)")
    reweight.add_argument("--events", nargs="+", help="only these events (full or short names)")
    reweight.add_argument("--n-draws", type=int, default=5000, help="equal-weight draws of each posterior (default 5000)")
    reweight.add_argument("--high-precision", action="store_true", help=HIGH_PRECISION + " (default: that of each run)")
    for command, default in ((run, "none"), (ladder, "none"), (pp, "none"), (catalogue, "lvk")):
        command.add_argument("--window-power", choices=WINDOW_POWERS, help="multiply the PSD by the power of the "
                             "window: lvk (as the LVK analysis of the event), all or none (default: GWSL_WINDOW_POWER "
                             f"if set, else {default}; see gwsl.data.window_power)")
        command.set_defaults(window_default=default)
    estimate = commands.add_parser("estimate", help="(experimental) estimate the time of a run on this device from a short run and "
                                   "the numbers of iterations of the same run made elsewhere (see gwsl.estimate)")
    estimate.add_argument("reference", help="the result.json of the run made elsewhere")
    estimate.add_argument("--iterations", type=int, default=20, help="the iterations of each stage that are run "
                          "(default 20)")
    estimate.add_argument("--warm-up", type=int, default=5, help="the first of them, left out of the time per "
                          "iteration (default 5)")
    estimate.add_argument("--counts", nargs="+", default=[], help="more result.json of the same configuration whose "
                          "numbers of iterations to scale to as well")
    estimate.add_argument("--out", help="write the estimate to this JSON file")
    estimate.add_argument("--revision", default=REVISION, help=f"revision of the dataset (default {REVISION})")
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["catalogue"] and (len(argv) == 1 or argv[1] not in actions.choices and argv[1] not in ("-h", "--help")):
        argv.insert(1, "run")                                       # gwsl catalogue [options] is gwsl catalogue run
    args = parser.parse_args(argv)
    if args.command == "ladder":
        from .ladder import main as ladder_main

        ladder_main(args, argv)
        return
    if hasattr(args, "window_default"):
        set_window_power(command_window_power(args.window_default, args.window_power))
    if args.command == "estimate":
        _estimate(args)
        return
    if args.command == "reweight":
        from .reweight import reweight_catalogue

        out = reweight_catalogue(args.folder, args.events, args.n_draws, log=lambda m: print(m, flush=True),
                                 spintaylor_end="lal" if args.high_precision else None)
        print(f"{len(out)} events -> {Path(args.folder) / 'exact.json'}", flush=True)
        return
    if args.command == "catalogue" and args.action != "run":
        _workflow(args)
        return
    if args.command == "catalogue":
        from .catalogue import PRESETS, run_catalogue

        if args.preset and args.rung != "12":     # the settings of a preset are those of the sampler of rung 12
            raise SystemExit(f"--preset {args.preset} is the catalogue at rung 12, not rung {args.rung}")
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
                               args.revision, log=lambda m: print(m, flush=True),
                               mc_prior=args.mc_prior or preset["mc_prior"], **settings)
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
            readme = {k: v for k, v in (("title", args.title),
                                         ("about", args.about and Path(args.about).read_text().strip()),
                                         ("notes", args.notes and Path(args.notes).read_text())) if v}
            annotations = json.loads(Path(args.annotations).read_text()) if args.annotations else None
            c.build(args.root, args.repo_id, log=log, reference=args.reference, jobs=args.jobs,
                    annotations=annotations, **readme)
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


def _estimate(args):
    """gwsl estimate (see gwsl.estimate)."""
    from .estimate import estimate, rescale

    out = estimate(args.reference, args.iterations, args.warm_up, args.revision, log=lambda m: print(m, flush=True))
    out["counts"] = {path: rescale(out, path) for path in args.counts}
    for path, t in out["counts"].items():
        print(f"with the iterations of {path}: {t:.1f} s", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n")


def _pp(args):
    from . import pp
    from .run import folder, get_event, hardware, waveform_of

    log = lambda m: print(m, flush=True)
    event, _ = get_event(args.event)
    waveform = args.waveform or waveform_of(event)
    rung = f"rung{args.rung}"
    if not args.score_only:
        if not pp.set_path(args.out, event.name, waveform).exists():
            log(f"set: {pp.make_set(event, args.n, args.out, log=log, waveform=waveform)}")
        pp.run_set(event, args.out, rung, only=args.only, log=log, waveform=waveform)
    root = folder(args.out, event.name, 1, waveform, rung, hardware()["label"]).parent
    result = pp.score(root)
    log(f"{result['n']} injections: combined p = {result['p_combined']:.3f} "
        f"({'passed' if result['passed'] else 'failed'}) -> {root / 'pp.json'}")


def _workflow(args):
    """gwsl catalogue compare|escalate|summarise (see gwsl.workflow)."""
    from . import workflow

    log = lambda m: print(m, flush=True)
    if args.action == "publish":
        from .release import publish

        text = {"title": args.title, "reference_hardware": args.reference_hardware,
                "about": args.about and Path(args.about).read_text(), "notes": args.notes and Path(args.notes).read_text(),
                "causes": args.causes and json.loads(Path(args.causes).read_text()),
                "cards": "reference" if args.reference_only else None}
        if not args.repo_id and not args.out:
            raise SystemExit("gwsl catalogue publish: give --repo-id, or --out to build without committing")
        result = publish(args.folder, args.repo_id, args.root, args.out, args.jobs, args.message, args.reference,
                         download=bool(args.repo_id), log=log, **text)
        print(result if not args.out else f"{len(result)} files in {args.out}", flush=True)
        return
    if args.action == "remake":
        from .release import remake

        if args.events and not args.out:
            raise SystemExit("gwsl catalogue remake: --events needs --out (a remake of some events is a check)")
        result = remake(args.repo_id, args.out, args.jobs, args.reference, args.message, args.events, log=log,
                        cards="reference" if args.reference_only else None)
        print(result if not args.out else f"{len(result)} files in {args.out}", flush=True)
        return
    if args.action == "compare":
        from .compare import compare_catalogue

        rows = compare_catalogue(args.folder, args.root, args.events, args.jobs, log=log)
        print(f"{len(rows)} runs, {sum('error' in r for r in rows.values())} errors -> "
              f"{Path(args.folder) / 'comparison.json'}", flush=True)
        return
    folder = Path(args.folder)
    seed_1, seed_2 = Path(args.seed1 or folder / "seed1"), Path(args.seed2 or folder / "seed2")
    out = Path(args.out or folder)
    if args.action == "escalate":
        rows = workflow.summary_rows(seed_1, seed_2, args.root, log=log)
        events = workflow.to_escalate(rows)
        out.mkdir(parents=True, exist_ok=True)
        (out / "escalate.txt").write_text("".join(e + "\n" for e in events))
        print(f"{len(events)} events to escalate -> {out / 'escalate.txt'}:", " ".join(events), flush=True)
        return
    escalated = args.escalated if args.escalated is not None else (
        [folder / "escalated"] if (folder / "escalated").exists() else [])
    rows, escalation, choice = workflow.summarise(seed_1, seed_2, escalated, out, args.root, args.title, log=log)
    print(f"{len(rows)} events, {len(escalation)} escalated, "
          f"{sum(bool(c.get('flags')) for c in choice.values())} chosen runs flagged -> {out}", flush=True)


if __name__ == "__main__":
    main()
