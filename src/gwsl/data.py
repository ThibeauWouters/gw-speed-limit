"""Loading the strain and noise data for an event from the LVK catalogue dataset on Hugging Face.

The dataset (``speed-limits/lvk-catalogue``) holds one folder per event, with the strain around the event for each
detector, the PSD used in the LVK analysis, and the LVK analysis settings. This module downloads the files we need for
a single event (or reads them from a local folder with the same layout), cuts out the analysis segment and returns the
data in the frequency domain, which is the form the likelihood works with.
"""
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.signal.windows import tukey

DATASET = "speed-limits/lvk-catalogue"
REVISION = "v1.0"
# Whether the PSD is multiplied by the power of the window, mean(w^2), as bilby did before version 2.3 (its
# ``window_factor``; since then only with BILBY_INCORRECT_PSD_NORMALIZATION set): "lvk" follows the LVK analysis of each
# event (see ``window_power``), "all" multiplies every event's PSD, "none" none. The ladder is run with "none" and the
# catalogue with "lvk", which the commands set (``set_window_power``); GWSL_WINDOW_POWER, if set, overrides the default
# of a command, and the default of the library is "lvk"
WINDOW_POWERS = ("lvk", "all", "none")
WINDOW_POWER = os.environ.get("GWSL_WINDOW_POWER") or "lvk"
assert WINDOW_POWER in WINDOW_POWERS, f"GWSL_WINDOW_POWER={WINDOW_POWER!r}: lvk, all or none"


def set_window_power(rule):
    """Set the rule of the window power (``WINDOW_POWERS``) for what follows in this process."""
    global WINDOW_POWER
    if rule not in WINDOW_POWERS:
        raise ValueError(f"window power {rule!r}: lvk, all or none")
    WINDOW_POWER = rule


def command_window_power(default, option=None):
    """The rule of the window power of a command: ``option`` (its --window-power) if given, else GWSL_WINDOW_POWER if
    set, else the command's own ``default``."""
    return option or os.environ.get("GWSL_WINDOW_POWER") or default


def recorded_window_power(info, missing=None):
    """The rule that gives a run's PSD again, from its ``result.json``: "all" or "none" as the factor was applied or
    not, or ``missing`` (None: the current rule) for a run from before it was recorded."""
    record = info.get("analysis", {}).get("window_power")
    return missing if record is None else ("all" if record["applied"] else "none")


@dataclass
class Event:
    """The data for one event, as held in the dataset.

    Attributes:
        name: the full event name, e.g. ``GW150914_095045``.
        detectors: the detectors used in the LVK analysis.
        strain: for each detector, the strain array, its GPS start time and its sampling rate.
        psd: for each detector, the frequencies and the one-sided PSD used in the LVK analysis.
        settings: the LVK analysis settings (segment, frequency band, roll-off, and so on).
        priors: the priors of the LVK analysis, as written by bilby.
        info: the rest of ``event.json``, which records where every file came from.
        calibration: for each detector with one, the calibration uncertainty envelope released with the LVK analysis,
            as rows of the frequency and the median, lower and upper amplitude and phase.
    """

    name: str
    detectors: list
    strain: dict
    psd: dict
    settings: dict
    priors: dict = field(repr=False)
    info: dict = field(repr=False)
    calibration: dict = field(default_factory=dict, repr=False)


@dataclass
class FrequencyData:
    """The data of an analysis segment in the frequency domain, restricted to the analysis band.

    Attributes:
        f: the frequencies in the band [Hz].
        df: the frequency spacing, i.e. one over the segment duration [Hz].
        data: for each detector, the windowed Fourier transform of the strain (in strain / Hz).
        psd: for each detector, the PSD interpolated onto ``f`` [1 / Hz].
        t_start: the GPS time of the first sample of the segment.
    """

    f: np.ndarray
    df: float
    data: dict
    psd: dict
    t_start: float


def event_folder(name, revision=REVISION, repo_id=DATASET, cache_dir=None):
    """Download the files of one event (its strain, PSDs, calibration envelopes and metadata, without its plots) and
    return the local folder.

    The name can be the short name (``GW150914``) or the full one (``GW150914_095045``). Files are cached by
    ``huggingface_hub``, so the download only happens once per revision.
    """
    from huggingface_hub import hf_hub_download, snapshot_download

    if "_" not in name:
        table = hf_hub_download(repo_id, "events.csv", repo_type="dataset", revision=revision, cache_dir=cache_dir)
        import csv

        with open(table) as f:
            names = {row["gwosc_name"]: row["event"] for row in csv.DictReader(f)}
        if name not in names:
            raise KeyError(f"{name} is not in {repo_id} (revision {revision})")
        name = names[name]
    root = snapshot_download(repo_id, repo_type="dataset", revision=revision, cache_dir=cache_dir,
                             allow_patterns=[f"events/{name}/*.json", f"events/{name}/strain/*", f"events/{name}/psd/*",
                                             f"events/{name}/calibration/*"])
    return Path(root) / "events" / name


def load_event(name, revision=REVISION, repo_id=DATASET, cache_dir=None):
    """Load the strain, PSDs, LVK settings and LVK priors of an event from the dataset."""
    return read_event(event_folder(name, revision, repo_id, cache_dir))


def read_event(folder):
    """Read an event from a local folder with the layout of an event in the dataset.

    The folder holds ``event.json`` (the paths of the strain and PSD files), ``lvk_metadata.json`` (the analysis
    settings and priors), and the strain and PSD files. This is how data that are not in the dataset, e.g. simulated
    data, are analysed.
    """
    folder = Path(folder)
    info = json.loads((folder / "event.json").read_text())
    lvk = json.loads((folder / "lvk_metadata.json").read_text())
    settings = config_settings(lvk["settings"], lvk.get("config"))
    strain, psd = {}, {}
    for det in settings["detectors"]:
        with np.load(folder / info["strain"][det]["path"]) as z:
            strain[det] = (z["strain"], float(z["gps_start"]), float(z["sample_rate"]))
        f, s = np.loadtxt(folder / info["psd"][det]["path"], unpack=True)
        psd[det] = (f, s)
    calibration = {det: np.loadtxt(folder / c["envelope"]) for det, c in info.get("calibration", {}).items()
                   if "envelope" in c and (folder / c["envelope"]).exists()}
    return Event(info["event"], list(settings["detectors"]), strain, psd, settings, lvk["priors"], info, calibration)


def _frequencies(text):
    """A frequency setting of a bilby_pipe config: '20', or '{ H1:20, L1:20, waveform: 10.0 }' -> a dict (key 'all'
    for a single value)."""
    import re

    text = str(text).strip()
    if text.startswith("{"):
        return {k.strip("'\""): float(v) for k, v in re.findall(r"([\w'\"]+)\s*:\s*([-+0-9.eE]+)", text)}
    try:
        return {"all": float(text)}
    except ValueError:
        return {}


def config_settings(settings, config):
    """The analysis settings of an event, with what the LVK's bilby_pipe config states and the settings leave out or
    assume.

    - ``waveform_f_min``: the frequency from which the LVK generated the waveform (bilby_pipe's ``minimum_frequency``
      entry ``waveform``), below the band of the likelihood; for IMRPhenomXPHM-SpinTaylor it sets where the PN
      integration of the angles starts (and so whether LAL falls back to the MSA angles for heavy binaries). Absent
      when the config gives none, in which case the waveform starts at the band.
    - ``tukey_roll_off``: the config's, where the settings assumed a default instead.

    The settings are returned as a new dict; what changed is listed under ``from_config``.
    """
    out = dict(settings)
    config = {k.replace("-", "_"): v for k, v in (config or {}).items()}
    changed = []
    wf = _frequencies(config.get("minimum_frequency", "")).get("waveform")
    if wf is not None and wf < min(out["f_min"].values()):
        out["waveform_f_min"] = wf
        changed.append(f"waveform_f_min {wf}")
    try:
        roll_off = float(config.get("tukey_roll_off"))
    except (TypeError, ValueError):
        roll_off = None
    if roll_off is not None and abs(roll_off - float(out["tukey_roll_off"])) > 1e-9:
        changed.append(f"tukey_roll_off {out['tukey_roll_off']} -> {roll_off}")
        out["tukey_roll_off"] = roll_off
    if changed:
        out["from_config"] = changed
    return out


def waveform_f_min(event, fd):
    """The lowest frequency of the waveform: the LVK's ``waveform_f_min`` (see ``config_settings``) where it is below
    the band of the data ``fd``, else the start of the band."""
    return min(float(event.settings.get("waveform_f_min", fd.f[0])), float(fd.f[0]))


def segment(x, t0, rate, start, duration):
    """Cut ``duration`` seconds out of a strain array starting at GPS time ``t0``.

    The segment starts at the last sample at or before ``start``, so its start can differ from ``start`` by up to one
    sample. We return the segment and the GPS time of its first sample.
    """
    i0 = int(np.floor((start - t0) * rate + 1e-9))
    n = round(duration * rate)
    if i0 < 0 or i0 + n > len(x):
        raise ValueError(f"the segment [{start}, {start + duration}) is not inside the strain held in the dataset")
    return np.asarray(x[i0:i0 + n], dtype=np.float64), t0 + i0 / rate


def window_power(event, rule=None):
    """Whether the PSD of an event is multiplied by the power of the window, and why.

    The windowed noise has power mean(w^2) S, and bilby multiplied the PSD by that factor until version 2.3, so the LVK
    analyses of GWTC-1, GWTC-2.1 and GWTC-3 have it (the LALInference ones are taken to follow them) and those of
    GWTC-4 and later (bilby 2.6) do not. The largest ln L of the LVK posteriors confirms this: against ours without the
    factor it is higher by a median 9% at network SNR above 15 in GWTC-2.1 and GWTC-3, and by 0.3-0.7% in GWTC-4.1 and
    GWTC-5.0 (1 / mean(w^2) = 1.14 for the usual window, before the noise terms). Under the rule "lvk" an event follows
    its release (none for an event of no release); a simulated event (``info["simulated"]``) has no factor.

    Returns:
        (True or False, the reason).
    """
    rule = WINDOW_POWER if rule is None else rule
    if rule != "lvk":
        return rule == "all", f"window power {rule}"
    if event.info.get("simulated"):
        return False, "simulated data"
    release = event.info.get("release", "")
    if release.startswith(("GWTC-1", "GWTC-2", "GWTC-3")):
        return True, f"{release}: the LVK analysis (bilby < 2.3 or LALInference) has the window factor"
    return False, f"{release or 'no release'}: the LVK analysis (bilby >= 2.3) has no window factor"


def window_info(event):
    """What ``result.json`` records of the window power of an event: whether it applied, why, and the rule."""
    applied, reason = window_power(event)
    return {"applied": applied, "reason": reason, "rule": WINDOW_POWER}


def frequency_domain(event, duration=None, post_trigger=None, f_min=None, f_max=None, roll_off=None, rule=None):
    """The windowed Fourier transform of the analysis segment and the PSD, in the analysis band.

    Every argument defaults to the LVK analysis settings of the event. The segment ends ``post_trigger`` seconds after
    the trigger time, it is multiplied by a Tukey window that rises over ``roll_off`` seconds at each end (as in
    bilby), and the band keeps the frequencies with ``f_min <= f <= f_max``. The strain is used at the sampling rate
    held in the dataset, without resampling, which is fine since the band sits well below the Nyquist frequency. Some
    of the LVK PSDs are infinite at frequencies outside the band, which we leave out when interpolating. Where the
    detectors start at different frequencies (with one highest frequency), the band starts at the lowest, and the PSD
    of each detector is infinite below its own start, which gives those frequencies no weight. The PSD is multiplied by
    the power of the window where ``window_power`` says so, under ``rule`` (by default ``WINDOW_POWER``).
    """
    s = event.settings
    duration = s["duration"] if duration is None else duration
    post_trigger = s["post_trigger_duration"] if post_trigger is None else post_trigger
    roll_off = s["tukey_roll_off"] if roll_off is None else roll_off
    starts = {det: s["f_min"][det] if f_min is None else f_min for det in event.detectors}
    hi = {s["f_max"][det] for det in event.detectors} if f_max is None else {f_max}
    if len(hi) > 1:
        raise NotImplementedError("the detectors have different highest frequencies; pass f_max explicitly")
    lo, hi = min(starts.values()), hi.pop()
    start = s["trigger_time"] + post_trigger - duration
    factor = window_power(event, rule)[0]
    data, psd = {}, {}
    for det in event.detectors:
        x, t0, rate = event.strain[det]
        seg, t_start = segment(x, t0, rate, start, duration)
        freqs = np.fft.rfftfreq(len(seg), 1 / rate)
        band = (freqs >= lo) & (freqs <= hi)
        window = tukey(len(seg), 2 * roll_off / duration)
        data[det] = (np.fft.rfft(seg * window) / rate)[band]
        f, s_n = event.psd[det]
        finite = np.isfinite(s_n)
        psd[det] = np.interp(freqs[band], f[finite], s_n[finite]) * (np.mean(window ** 2) if factor else 1.0)
        if starts[det] > lo:              # a detector whose band starts higher has no weight (and no data) below it
            psd[det] = np.where(freqs[band] >= starts[det], psd[det], np.inf)
            data[det] = np.where(freqs[band] >= starts[det], data[det], 0.0)
    return FrequencyData(freqs[band], 1 / duration, data, psd, t_start)
