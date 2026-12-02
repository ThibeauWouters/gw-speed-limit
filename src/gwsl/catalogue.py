"""Analysing a catalogue: every event of a class in the dataset (by default the binary black holes), one after the
other in one process.

The compiled functions of an analysis depend on the shapes of an event's data (the length of the segment, the band,
the detectors, the reference frequency and so the number of bins), not on its values, so the events are run in
groups of the same shapes (``bucket``): the first event of a group pays the compilation, and the others reuse it.
Nothing is padded to make groups larger, so every event is analysed exactly as on its own.

A run is resumable: an event whose result is already saved is skipped. An event that fails is logged and the run
goes on. ``<out>/catalogue.json`` records, for every event, its status, its analysis time (``time_total``), its wall
time from its local data to its files saved (``time_wall``), the JAX compilation it paid, ln Z and the number of
iterations, and for every process its start-up (from its start to that of its first event, mostly imports) and its
total wall time:

    <out>/catalogue.json
    <out>/<event>/<waveform>/<rung>/<hardware>/seed<seed>/...        the run of each event (see ``gwsl.run.save``)
"""
import csv
import json
import traceback
from pathlib import Path

from .data import DATASET, REVISION
from .run import WAVEFORMS, Stream, _now, analyse, folder, hardware, save
from .rungs import TOP

SHAPE = ["duration", "lvk_f_min", "lvk_f_max", "detectors_lvk", "lvk_f_ref"]    # the columns that fix the shapes

# The settings of the catalogue of IMRPhenomXPHM-SpinTaylor at rung 12: the chirp-mass prior and the settings of the
# precessing stages (see ``run_catalogue``). Every event runs at "default"; those whose two seeds disagree run again at
# "escalated", with twice the live points, longer blocks, more candidates and modes in the sky as well.
PRESETS = {
    "default": {"mc_prior": "auto", "settings": {
        "n_live": 4096, "n_delete": 1024, "epsilon": 0.05, "head": "", "block": "I" + "G" * 11, "n_blocks": 2,
        "adapt": None, "n_candidates": 8, "n_modes": 4, "mode_keys": ["phi_jl", "cos_theta_jn"], "pilot": False}},
    "escalated": {"mc_prior": "auto", "settings": {
        "n_live": 8192, "n_delete": 2048, "epsilon": 0.05, "head": "", "block": "I" + "G" * 23, "n_blocks": 2,
        "adapt": None, "n_candidates": 12, "n_modes": 4, "mode_keys": ["phi_jl", "cos_theta_jn", "zenith", "azimuth"],
        "pilot": False}},
}


def events_of(kind="BBH", revision=REVISION):
    """The rows of ``events.csv`` of the dataset for the events of a class (``BBH``, ``NSBH`` or ``BNS``; all of
    them if None)."""
    from huggingface_hub import hf_hub_download

    table = hf_hub_download(DATASET, "events.csv", repo_type="dataset", revision=revision)
    with open(table) as f:
        return [row for row in csv.DictReader(f) if kind is None or row["class"] == kind]


def bucket(row):
    """What fixes the shapes of the compiled functions of an event: the length of its segment, its band, its
    detectors and its reference frequency."""
    return tuple(row[k] for k in SHAPE)


def run_catalogue(out, kind="BBH", waveform=None, rung=TOP, seed=1, events=None, revision=REVISION, log=print,
                  mc_prior="search", **settings):
    """Analyse the events of a class of the dataset (or those named in ``events``) in this process, in groups of the
    same shapes, skipping those already saved under ``out``, and keep ``<out>/catalogue.json`` up to date.

    Args:
        out: the folder of the results.
        kind: the class of the events.
        waveform: the waveform model, by default that of the class of each event.
        rung: the rung of the ladder.
        seed: the random seed of every run.
        events: the names of the events to run (full or short), by default all those of the class.
        revision: the revision of the dataset.
        log: a function to report progress, or None.
        mc_prior: "search" for the chirp-mass prior from the search (``gwsl.rungs.search_mc_range``), the same rule
            for every event, or "lvk" for the range of the LVK prior.
        **settings: settings of the analysis that differ from those of the rung (e.g. ``n_live`` and ``n_delete`` of
            the last stage, ``epsilon``, the phase tolerance of the bins of a precessing waveform, or
            ``spintaylor_end``; see ``gwsl.rungs.rung12`` and ``precessing_rung2``), the same for every event and
            recorded with each process.

    Returns:
        The record of the catalogue (the contents of ``catalogue.json``).
    """
    stream = Stream()
    rows = events_of(kind, revision)
    if events is not None:
        rows = [r for r in rows if r["event"] in events or r["gwosc_name"] in events]
    shapes = sorted({bucket(r) for r in rows})
    rows = sorted(rows, key=lambda r: (shapes.index(bucket(r)), r["event"]))
    path = Path(out) / "catalogue.json"
    record = json.loads(path.read_text()) if path.exists() else {"events": {}, "processes": []}
    process = {"started": _now(), "rung": rung, "waveform": waveform, "n_buckets": len(shapes), "events": []}
    if settings:
        process["settings"] = settings
    record["processes"].append(process)
    label = hardware()["label"]
    for row in rows:
        name = row["event"]
        model = waveform or WAVEFORMS[row["class"]]
        target = folder(out, name, seed, model, rung, label)
        if (target / "result.json").exists():
            continue
        clock = stream.event()
        entry = {"bucket": shapes.index(bucket(row)), "shape": dict(zip(SHAPE, bucket(row), strict=True)),
                 "waveform": model, "path": str(target)}
        try:
            result, info = analyse(name, seed, rung, revision, log=None, waveform=waveform, mc_prior=mc_prior,
                                   **settings)
            save(result, info, out, target, clock=clock)
            entry.update(status="done", log_evidence=result.log_evidence, log_evidence_error=result.log_evidence_error,
                         n_iterations=result.n_iterations, snr=info["trigger"]["snr"], n_bins=info["n_bins"],
                         prior_M_c=info["analysis"]["prior"]["M_c"], flags=flags(result, info),
                         **{k: info[k] for k in ("time_total", "time_wall", "time_jax_compile", "n_jax_compiles")})
        except Exception as error:                                  # noqa: BLE001 - one event must not stop the rest
            entry.update(status="failed", error=repr(error), traceback=traceback.format_exc(),
                         **clock.record())
        record["events"][name] = entry
        process["events"].append(name)
        process.update(stream.summary() | {"events": process["events"]})
        _write(path, record)
        if log is not None:
            if entry["status"] == "done":
                log(f"{name} (bucket {entry['bucket']}): ln Z {entry['log_evidence']:.2f}, {entry['time_total']:.2f} s "
                    f"analysis, {entry['time_wall']:.2f} s wall, {entry['n_jax_compiles']} compilations")
            else:
                log(f"{name} (bucket {entry['bucket']}): failed, {entry['error']}")
    process.update(stream.summary() | {"events": process["events"], "finished": _now()})
    _write(path, record)
    return record


RAIL = 0.01     # an event is flagged mc_rail if more than this of its weight lies in the outer RAIL of the M_c range


def flags(result, info):
    """What a reader of the catalogue should know about a run: ``mc_rail`` if the posterior reaches a bound of the
    chirp-mass prior (more than ``RAIL`` of the weight in the outer ``RAIL`` of the range on either side), and
    ``detector_left_out`` if a detector of the LVK analysis had no finite strain in the segment."""
    out = []
    lo, hi = info["analysis"]["prior"]["M_c"]
    m, w = result.samples["M_c"], result.weights
    edge = RAIL * (hi - lo)
    if w[m < lo + edge].sum() > RAIL or w[m > hi - edge].sum() > RAIL:
        out.append("mc_rail")
    if info["analysis"].get("detectors_left_out"):
        out.append("detector_left_out")
    return out


def _write(path, record):
    """Write the record, through a temporary file, so that it is never left half written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1) + "\n")
    tmp.replace(path)
