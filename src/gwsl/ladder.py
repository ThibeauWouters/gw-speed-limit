"""The whole ladder: the standard runs of every waveform model, in order, skipping those already saved.

    gwsl ladder --out results                                   every waveform, its standard rungs, seeds 1 2 3
    gwsl ladder --waveform IMRPhenomD --rungs 8 9 10 --out results
    gwsl ladder --dry-run                                       what would run, with the time on an RTX 4500 Ada

This is a thin driver over ``gwsl.run.analyse`` and ``gwsl.run.save``: each run is the same as that of
``gwsl run <event> --rung <n> --waveform <w> --seeds <s>``, in one process. A run whose ``result.json`` is already under
the folder of results (for this hardware) is skipped, so the ladder can be stopped and started again. A rung that is
not built for a waveform (``NotImplementedError``) is reported as skipped. The ladder is run without the power of the
window in the PSD (``--window-power none``, see ``gwsl.data.window_power``), as the published runs were.
"""
import json
import shlex
import sys
import time
from pathlib import Path

from .data import REVISION, set_window_power

# The standard set: the event of each waveform model and the rungs that are run in full. The other rungs are estimated
# from the cost of a likelihood call (rung 1 of IMRPhenomD_NRTidalv2, rungs 1 to 11 of IMRPhenomXPHM-SpinTaylor; see
# docs/ladder.md).
STANDARD = {
    "IMRPhenomD": ("GW150914", range(1, 13)),
    "IMRPhenomD_NRTidalv2": ("GW170817", range(2, 13)),
    "IMRPhenomXPHM": ("GW150914", range(1, 13)),
    "IMRPhenomXPHM-SpinTaylor": ("GW150914", (12,)),
}
SEEDS = (1, 2, 3)
WINDOW_POWER = "none"

# The median analysis time of a run (time_total, s) on the RTX 4500 Ada in the published ladder, for --dry-run
RTX_4500_ADA = {
    "IMRPhenomD": {1: 2801, 2: 592, 3: 125, 4: 166, 5: 3.5, 6: 1.4, 7: 6.1, 8: 5.8, 9: 2.4, 10: 4.8, 11: 1.7, 12: 0.2},
    "IMRPhenomD_NRTidalv2": {2: 883, 3: 63, 4: 77, 5: 5.1, 6: 4.8, 7: 12, 8: 13, 9: 9.0, 10: 12, 11: 7.3, 12: 1.2},
    "IMRPhenomXPHM": {1: 18355, 2: 8116, 3: 6872, 4: 7439, 5: 1190, 6: 1185, 7: 7150, 8: 227, 9: 113, 10: 239, 11: 134,
                      12: 70.5},
    "IMRPhenomXPHM-SpinTaylor": {12: 22.3},
}


def plan(waveforms=None, rungs=None, seeds=SEEDS):
    """The runs of the ladder, in order: (event, waveform, rung number, seed), for the standard set restricted to
    ``waveforms`` and ``rungs`` (all if None)."""
    return [(event, waveform, rung, seed)
            for waveform, (event, standard) in STANDARD.items() if waveforms is None or waveform in waveforms
            for rung in standard if rungs is None or rung in rungs
            for seed in seeds]


def saved(out, event, waveform, rung, seed, label):
    """The folder of a run already saved under ``out`` on the hardware ``label``, or None. The folder of an event is
    its full name (``GW150914_095045``), which starts with the short one."""
    for path in sorted(Path(out).glob(f"{event}*/{waveform}/rung{rung}/{label}/seed{seed}/result.json")):
        return path.parent
    return None


def _duration(seconds):
    if seconds is None:
        return "?"
    return f"{seconds:.1f} s" if seconds < 100 else f"{seconds / 60:.0f} min" if seconds < 6000 else f"{seconds / 3600:.1f} h"


def run_ladder(out="results", waveforms=None, rungs=None, seeds=SEEDS, revision=REVISION, window_power=WINDOW_POWER,
               dry_run=False, command=None, log=print, **settings):
    """Run the ladder (see the module) and return a row per run: event, waveform, rung, seed, status (run, saved,
    skipped or planned), time_total, ln Z and the folder. ``settings`` go to ``gwsl.run.analyse`` (e.g. ``n_live``)."""
    from .run import Stream, analyse, hardware, save

    set_window_power(window_power)
    label = hardware()["label"]
    rows, not_built = [], set()
    stream = Stream() if not dry_run else None
    for event, waveform, rung, seed in plan(waveforms, rungs, seeds):
        row = {"event": event, "waveform": waveform, "rung": rung, "seed": seed, "time_total": None,
               "log_evidence": None, "path": None}
        rows.append(row)
        path = saved(out, event, waveform, rung, seed, label)
        if path is not None:
            info = json.loads((path / "result.json").read_text())
            row.update(status="saved", time_total=info.get("time_total"), log_evidence=info.get("log_evidence"),
                       path=str(path))
            continue
        if dry_run:
            row.update(status="planned", time_total=RTX_4500_ADA.get(waveform, {}).get(rung))
            continue
        if (waveform, rung) in not_built:
            row["status"] = "skipped"
            continue
        if log:
            log(f"{event} {waveform} rung {rung} seed {seed}")
        clock = stream.event()
        t0 = time.perf_counter()
        try:
            result, info = analyse(event, seed, f"rung{rung}", revision, log=log, waveform=waveform, **settings)
        except NotImplementedError as error:
            not_built.add((waveform, rung))
            row["status"] = "skipped"
            if log:
                log(f"{waveform} rung {rung}: skipped ({error}) after {time.perf_counter() - t0:.1f} s")
            continue
        info["command"] = command or shlex.join(["gwsl", "ladder"])
        path = save(result, info, out, clock=clock)
        row.update(status="run", time_total=info["time_total"], log_evidence=result.log_evidence, path=str(path))
        if log:
            log(f"{event} {waveform} rung {rung} seed {seed}: ln Z = {result.log_evidence:.2f} +/- "
                f"{result.log_evidence_error:.2f}, {info['time_total']:.2f} s -> {path}")
    return rows


def summary(rows, dry_run=False):
    """A table of the runs of the ladder, as text."""
    lines = [f"{'waveform':<25} {'rung':>4} {'seed':>4}  {'status':<8} {'time_total':>10} {'ln Z':>9}"]
    for r in rows:
        t = r["time_total"]
        time_text = ("~" + _duration(t)) if r["status"] == "planned" else _duration(t) if t is not None else "-"
        ln_z = f"{r['log_evidence']:.2f}" if r["log_evidence"] is not None else "-"
        lines.append(f"{r['waveform']:<25} {r['rung']:>4} {r['seed']:>4}  {r['status']:<8} {time_text:>10} {ln_z:>9}")
    counts = {s: sum(r["status"] == s for r in rows) for s in ("run", "saved", "skipped", "planned")}
    lines.append(", ".join(f"{n} {s}" for s, n in counts.items() if n))
    if dry_run:
        planned = [r["time_total"] for r in rows if r["status"] == "planned"]
        known = [t for t in planned if t is not None]
        lines.append(f"about {_duration(sum(known))} on an RTX 4500 Ada for the {len(known)} planned runs with a time"
                     + (f" ({len(planned) - len(known)} without)" if len(known) < len(planned) else "")
                     + "; compilation and loading the data come on top")
    return "\n".join(lines)


def main(args, argv=None):
    """gwsl ladder (see the module), from the parsed arguments."""
    from .data import command_window_power

    rule = command_window_power(WINDOW_POWER, args.window_power)
    log = lambda m: print(m, flush=True)
    if rule != WINDOW_POWER:
        log(f"window power: {rule} (the published ladder has {WINDOW_POWER})")
    sampler = {k: getattr(args, k) for k in ("n_live", "n_delete") if getattr(args, k)}
    rows = run_ladder(args.out, args.waveform, args.rungs, args.seeds, args.revision, rule, args.dry_run,
                      shlex.join(["gwsl", *(sys.argv[1:] if argv is None else argv)]), log=log, **sampler)
    print(summary(rows, args.dry_run), flush=True)
