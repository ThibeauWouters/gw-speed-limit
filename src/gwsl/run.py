"""Running the analysis of an event, and saving the result.

An analysis is fully set by the event, the rung and the settings of the sampler: everything else (the data, the PSDs,
the band, the prior) comes with the event, from the LVK analysis for an event in the dataset. The rungs are those of
``gwsl.rungs``, and the default is the top of the ladder.
"""
import hashlib
import json
import os
import platform
import re
import subprocess
import time
from dataclasses import asdict
from datetime import UTC, datetime
from functools import lru_cache
from importlib import metadata
from pathlib import Path

import jax
import jax.extend
import numpy as np

from . import __version__
from .data import DATASET, REVISION, Event, event_folder, frequency_domain, read_event, waveform_f_min, window_info
from .detectors import sidereal_time
from .likelihood import phase_marginalised_likelihood
from .prior import (
    PUBLISHED,
    BNSPrior,
    NSBHPrior,
    PrecessingPrior,
    Prior,
    TidalPrior,
    bns_bounds,
    component_masses,
    lvk_bounds,
    lvk_prior,
    nsbh_bounds,
)
from .rungs import RUNGS, TOP

WAVEFORM = "IMRPhenomD"
# the model for each class of event
WAVEFORMS = {"BBH": "IMRPhenomD", "BNS": "IMRPhenomD_NRTidalv2", "NSBH": "IMRPhenomNSBH"}
PACKAGES = ["numpy", "scipy", "jax", "jaxlib", "jax-cuda12-plugin", "ripplegw", "blackjax", "huggingface_hub"]


def get_event(event, revision=REVISION):
    """An event from its name in the dataset, from a local folder with the same layout, or an ``Event`` as it is.

    Returns:
        The ``gwsl.data.Event``, and a record of where its data came from: the dataset, its revision and the commit
        that revision points to, or the local folder, together with the sha256 of every strain and PSD file read.
    """
    if isinstance(event, Event):
        return event, {"source": "in memory"}
    if Path(event).is_dir():
        path = Path(event).resolve()
        source = {"source": str(path)}
    else:
        path = event_folder(event, revision)
        source = {"source": DATASET, "revision": revision, "commit": path.parents[1].name}
    event = read_event(path)
    files = [event.info[kind][det]["path"] for kind in ("strain", "psd") for det in event.detectors]
    source["sha256"] = {name: hashlib.sha256((path / name).read_bytes()).hexdigest() for name in files}
    return event, source


def finite_detectors(event):
    """The event without the detectors whose strain is not finite throughout the analysis segment (e.g. Virgo in
    GW190720_000836, whose LVK analysis used only the LIGO detectors), and the names of those left out."""
    from dataclasses import replace

    from .data import segment

    s = event.settings
    start = s["trigger_time"] + s["post_trigger_duration"] - s["duration"]
    left_out = [det for det in event.detectors
                if not np.all(np.isfinite(segment(*event.strain[det], start, s["duration"])[0]))]
    if not left_out:
        return event, []
    if len(left_out) == len(event.detectors):
        raise ValueError("no detector has finite strain throughout the analysis segment")
    return replace(event, detectors=[det for det in event.detectors if det not in left_out]), left_out


def waveform_of(event):
    """The waveform model for an event, from its class in the dataset (``WAVEFORMS``); IMRPhenomD if it has none."""
    return WAVEFORMS[event.info.get("class", "BBH")]


def setup(event, revision=REVISION, waveform=None):
    """Get an event and build its likelihood and prior.

    The prior is that of the LVK analysis of the event, or the published one (``gwsl.prior.PUBLISHED``) where the
    dataset does not hold it. A binary neutron star with a published prior is analysed at the sky position of its host
    galaxy, and one with priors of its own with a free sky position.

    Args:
        event: the name of an event in the dataset, a local folder with the layout of an event in the dataset, or a
            ``gwsl.data.Event``.
        revision: the revision of the dataset, if the event is read from it.
        waveform: the waveform model, by default that of the class of the event (see ``waveform_of``).

    Returns:
        The event (a ``gwsl.data.Event``), the name of its waveform model, the log likelihood and the prior.
    """
    event, _ = get_event(event, revision)
    s = event.settings
    waveform = waveform or waveform_of(event)
    if waveform.startswith("IMRPhenomXPHM"):
        return (event, waveform, *_precessing(event, waveform))
    log_likelihood = phase_marginalised_likelihood(frequency_domain(event), event.detectors, s["trigger_time"], s["f_ref"],
                                                   waveform)
    return event, waveform, log_likelihood, prior_of(event, waveform)


def prior_of(event, waveform):
    """The prior of an event (a ``gwsl.data.Event``) for a waveform model: that of the LVK analysis of the event, or
    the published one (``gwsl.prior.PUBLISHED``) where the dataset does not hold it."""
    s = event.settings
    if waveform.startswith("IMRPhenomXPHM"):
        return PrecessingPrior(lvk_bounds(event.priors, s["trigger_time"]), event.detectors,
                               sidereal_time(s["trigger_time"]))
    if waveform == "IMRPhenomD":
        return Prior(lvk_bounds(event.priors, s["trigger_time"]), event.detectors, sidereal_time(s["trigger_time"]))
    if waveform == "IMRPhenomNSBH":
        return NSBHPrior(nsbh_bounds(event.priors, s["trigger_time"]), event.detectors, sidereal_time(s["trigger_time"]))
    if event.priors:                      # a free sky position; without priors, the published one at the host galaxy
        return BNSPrior(bns_bounds(event.priors, s["trigger_time"]), event.detectors, sidereal_time(s["trigger_time"]))
    return TidalPrior(**PUBLISHED[event.info.get("gwosc_name", event.name)])


def _precessing(event, waveform):
    """The likelihood and prior of IMRPhenomXPHM or IMRPhenomXPHM-SpinTaylor; for the latter, the static settings of
    the waveform are sized for the prior of the event."""
    from .likelihood import precessing_likelihood

    s = event.settings
    fd = frequency_domain(event)
    prior = prior_of(event, waveform)
    if waveform == "IMRPhenomXPHM":
        return precessing_likelihood(fd, event.detectors, s["trigger_time"], s["f_ref"]), prior
    f_min = waveform_f_min(event, fd)
    static = spintaylor_settings(prior.bounds, f_min, s["f_ref"], fd.df, float(fd.f[-1]))
    return precessing_likelihood(fd, event.detectors, s["trigger_time"], s["f_ref"], waveform, static, f_min=f_min), prior


def spintaylor_settings(bounds, f_min, f_ref, delta_f, f_max):
    """The static settings of IMRPhenomXPHM-SpinTaylor (``gwsl.xphm_st.settings``) for a prior with these ranges (a
    ``gwsl.prior.Bounds``), with a margin below its smallest total mass and symmetric mass ratio."""
    from .xphm_st import settings

    total_mass = sum(component_masses(bounds.M_c[0], 1.0))                  # the smallest total mass of the prior
    eta = bounds.q_min / (1 + bounds.q_min) ** 2
    return settings(f_min, f_ref, delta_f, f_max, 0.99 * total_mass, 0.99 * eta)


def analyse(event, seed=1, rung=TOP, revision=REVISION, log=print, waveform=None, **settings):
    """Analyse an event.

    Args:
        event: the name of an event in the dataset, short (``GW150914``) or full (``GW150914_095045``), a local folder
            with the layout of an event in the dataset, or a ``gwsl.data.Event``.
        seed: the random seed of the sampler.
        rung: the rung of the ladder (see ``gwsl.rungs``), by default the top one.
        waveform: the waveform model, by default that of the class of the event.
        revision: the revision of the dataset, if the event is read from it.
        log: a function to report progress, or None.
        **settings: settings of the sampler, which override the defaults of ``gwsl.sampler.nested_sampling``, and
            options of the rung, such as ``spintaylor_end`` of IMRPhenomXPHM-SpinTaylor
            (``gwsl.rungs.precessing_rung2``; dropped for the other waveforms).

    Returns:
        The ``gwsl.sampler.Result``, and a dictionary that records what was run: the event, waveform and rung, where
        the data came from (see ``get_event``), the analysis settings and prior ranges, the code and its environment
        (see ``environment``), the hardware (see ``hardware``), when the run started and finished, and the time taken
        to load the data and build the likelihood.
    """
    started = _now()
    t0 = time.perf_counter()
    event, data = get_event(event, revision)
    event, left_out = finite_detectors(event)
    event, waveform, log_likelihood, prior = setup(event, waveform=waveform)
    time_setup = time.perf_counter() - t0
    if waveform != "IMRPhenomXPHM-SpinTaylor":    # the end of the SpinTaylor angles is an option of that waveform alone
        settings.pop("spintaylor_end", None)
    if settings.get("mc_prior") == "auto":     # the LVK's range where the event has an LVK prior, else the search's
        settings["mc_prior"] = "lvk" if "chirp_mass" in (event.priors or {}) else "search"
    result, extra = RUNGS[rung](event, log_likelihood, prior, waveform=waveform, seed=seed, log=log, **settings)
    s = event.settings
    analysis = {"detectors": event.detectors, "trigger_time": s["trigger_time"], "duration": s["duration"],
                "post_trigger_duration": s["post_trigger_duration"], "f_min": s["f_min"], "f_max": s["f_max"],
                "tukey_roll_off": s["tukey_roll_off"], "f_ref": s["f_ref"], "prior": asdict(prior.bounds),
                "window_power": window_info(event)}
    if left_out:
        analysis["detectors_left_out"] = left_out
    if "prior_M_c" in extra.get("trigger", {}):        # the chirp-mass prior from the search (see gwsl.rungs)
        analysis["prior"]["M_c"] = list(extra["trigger"]["prior_M_c"])
        analysis["mc_prior"] = "search"
    elif "mc_prior" in settings:
        analysis["mc_prior"] = settings["mc_prior"]
    if isinstance(prior, TidalPrior):
        analysis["prior"].update(lambda_max=prior.lambda_max, ra=prior.ra, dec=prior.dec)
    else:
        analysis["lvk_prior"] = lvk_prior(event.priors, prior.bounds)
    info = {"event": event.name, "waveform": waveform, "rung": rung, "data": data, "analysis": analysis,
            "code": environment(), "hardware": hardware(), "started": started, "finished": _now(),
            "time_setup": time_setup, **extra}
    return result, info


@lru_cache
def environment():
    """The version and git commit of the code, the versions of Python and of the packages it depends on, the sha256 of
    ``uv.lock`` in a checkout, and ``XLA_FLAGS``, which can change both the speed and the results of a run (found once
    in a process)."""
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    lock = Path(__file__).resolve().parents[2] / "uv.lock"
    return {"version": __version__, "commit": _commit(), "python": platform.python_version(), "packages": packages,
            "uv_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.exists() else None,
            "xla_flags": os.environ.get("XLA_FLAGS")}


@lru_cache
def hardware():
    """The hardware the analysis runs on (found once in a process).

    Returns:
        A dictionary with the platform (``cpu`` or ``gpu``), the name of the chip (e.g. ``NVIDIA RTX 4500 Ada
        Generation``), the number of CPU threads available, the version of the platform (e.g. ``cuda 12090``) and of
        the GPU driver, and a short ``label`` (e.g. ``rtx-4500-ada``, or ``intel-core-i9-14900k-16t`` on a CPU with 16
        threads) under which the results are saved.
    """
    device = jax.devices()[0]
    threads = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    if device.platform == "cpu":
        name = _cpu_name()
        label = f"{_slug(name)}-{threads}t"
    else:
        name = device.device_kind
        label = _slug(name)
    backend = jax.extend.backend.get_backend()
    return {"platform": "cpu" if device.platform == "cpu" else "gpu", "name": name, "label": label, "threads": threads,
            "platform_version": backend.platform_version.splitlines()[-1],
            "driver": None if device.platform == "cpu" else _gpu_driver()}


# The compilations of JAX in this process, for the record of each event: their number and the time of tracing,
# lowering and compiling them
_COMPILES = {"n": 0, "time": 0.0}
_COMPILE_EVENTS = ("/jax/core/compile/jaxpr_trace_duration", "/jax/core/compile/jaxpr_to_mlir_module_duration",
                   "/jax/core/compile/backend_compile_duration")


def _count_compiles(event, duration, **_):
    if event in _COMPILE_EVENTS:
        _COMPILES["time"] += duration
        _COMPILES["n"] += event == _COMPILE_EVENTS[-1]


jax.monitoring.register_event_duration_secs_listener(_count_compiles)


def _process_age():
    """The time since this process started [s], from /proc on Linux (None elsewhere)."""
    try:
        start = int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]) / os.sysconf("SC_CLK_TCK")
        boot = next(float(line.split()[1]) for line in Path("/proc/stat").read_text().splitlines()
                    if line.startswith("btime"))
    except (OSError, ValueError, StopIteration):
        return None
    return time.time() - boot - start


class Stream:
    """The times of a process that analyses many events one after the other, with the compiled functions of the
    first reused by the others.

    ``event()`` starts the clock of an event (before its data are loaded or simulated), and is passed to ``save``,
    which records in the event's ``result.json`` its wall time to the files saved (``time_wall``) and the time it spent
    tracing and compiling JAX functions (``time_jax_compile``, ``n_jax_compiles``), next to the time of the analysis
    itself (``time_total``). ``summary()`` gives the start-up of the process (from its start to that of the first
    event, mostly imports), its total wall time and the record of each event.
    """

    def __init__(self):
        self.t_start = time.perf_counter()
        age = _process_age()
        self.time_before = 0.0 if age is None else age            # from the start of the process to this object
        self.events = []

    def event(self):
        return _EventClock(self)

    def summary(self):
        first = self.events[0]["start"] if self.events else 0.0
        return {"time_startup": self.time_before + first, "time_process": self.time_before + time.perf_counter()
                - self.t_start, "compiles": dict(_COMPILES), "events": self.events}


class _EventClock:
    def __init__(self, stream):
        self.stream, self.t0, self.compiles = stream, time.perf_counter(), dict(_COMPILES)

    def record(self):
        return {"time_wall": time.perf_counter() - self.t0, "time_jax_compile": _COMPILES["time"] - self.compiles["time"],
                "n_jax_compiles": _COMPILES["n"] - self.compiles["n"]}

    def done(self, info):
        """Add the record of the event, with what ``info`` says of it, to the stream."""
        keys = ("time_total", "time_wall", "time_jax_compile", "n_jax_compiles")
        self.stream.events.append({"event": info["event"], "start": self.t0 - self.stream.t_start,
                                   **{k: info[k] for k in keys}})


def folder(out, event, seed, waveform=WAVEFORM, rung=TOP, label=None):
    """The folder of one run: ``<out>/<event>/<waveform>/<rung>/<hardware label>/seed<seed>``."""
    return Path(out) / event / waveform / rung / (label or hardware()["label"]) / f"seed{seed}"


def save(result, info, out, path=None, clock=None):
    """Write the result of a run to its folder under ``out`` (see ``folder``), or to ``path`` if given, and return the
    folder.

    ``result.json`` holds the evidence, the number of iterations, the effective sample size, the times, the settings
    of the sampler and ``info``. ``samples.npz`` holds the samples (one array per parameter, in the sampled
    coordinates and in the physical parameters), their posterior weights, their log likelihoods and their log prior
    densities. With ``clock`` (from ``Stream.event``), ``result.json`` also holds the wall time of the event to its
    files saved and the compilation it paid (see ``Stream``).
    """
    if path is None:
        path = folder(out, info["event"], result.settings["seed"], info["waveform"], info["rung"],
                      info["hardware"]["label"])
    path.mkdir(parents=True, exist_ok=True)
    summary = {**info, "log_evidence": result.log_evidence, "log_evidence_error": result.log_evidence_error,
               "n_iterations": result.n_iterations, "n_samples": len(result.weights), "ess": float(result.ess),
               "time_sampling": result.time_sampling, "time_compile": result.time_compile, "settings": result.settings}
    extra = {k: getattr(result, k) for k in ("log_likelihood", "log_prior") if getattr(result, k) is not None}
    np.savez(path / "samples.npz", weights=result.weights, **extra, **result.samples)
    if clock is not None:
        times = clock.record()
        info.update(times)
        summary.update(times)
        clock.done(info)
    (path / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
    return path


def _now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def _gpu_driver():
    """The version of the NVIDIA driver, or None if it cannot be found."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True,
                             text=True, check=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return out.splitlines()[0].strip() if out.strip() else None


def _cpu_name():
    """The model name of the CPU, from ``/proc/cpuinfo`` on Linux."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _slug(name):
    """A short label for a chip, e.g. ``NVIDIA RTX 4500 Ada Generation`` -> ``rtx-4500-ada``."""
    name = re.sub(r"\((r|tm)\)|\bnvidia\b|\bgeneration\b|\bprocessor\b|\bcpu @.*", "", name.lower())
    return re.sub(r"[^a-z0-9]+", "-", name).strip("-")


def _commit():
    """The git commit of the code, with ``-dirty`` if it has uncommitted changes, or None outside a checkout."""
    root = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, capture_output=True,
                               text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit.strip() + ("-dirty" if dirty.strip() else "")
