"""Simulated signals in Gaussian noise, for testing the analysis on sources whose parameters are known.

An injection is a copy of a real event in which only the data change: the strain is a signal drawn from the prior of
the event plus Gaussian noise of a design sensitivity, and the PSD is that design sensitivity. Everything else (the
trigger time, the segment, the window, the band, the prior and the settings of the analysis) is that of the event, so
that the injection is analysed exactly as the event is, by the same code.

The signal is the model of the exact likelihood, i.e. IMRPhenomD projected onto each detector, at the parameters of the
draw and with a phase drawn uniformly, which the likelihood marginalises over. It is built on the frequencies of the
segment from half a hertz below the band, where it is switched on with a half-cosine, up to the Nyquist frequency.
The noise has independent real and imaginary parts in each frequency bin, with variance S / (4 df) each, wherever the
design curve is defined. Both are transformed to a time series of the length, sampling rate and start of the segment.

A set of injections is selected as a search would select candidates: we keep the draws whose network signal-to-noise
ratio, as found by the search of the pipeline (``gwsl.search``) on the simulated data, is at least ``SNR_MIN``.
"""
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .data import frequency_domain
from .detectors import OMEGA_EARTH, detector, project, response, sidereal_time
from .prior import Prior, lvk_bounds
from .search import matched_filter, template_bank
from .waveforms import phenomd

PSD = Path(__file__).parent / "psd"
DESIGN = {"H1": "LIGO-T1800044-v5-aLIGO_DESIGN.txt", "L1": "LIGO-T1800044-v5-aLIGO_DESIGN.txt"}
SNR_MIN = 12.0         # the smallest network signal-to-noise ratio of the search for a draw to be kept
RAMP = 0.5             # the width of the half-cosine that switches the signal on below the band [Hz]
SEED = 20261130        # the root of every random stream of a set


def design_psd(det):
    """The design sensitivity of a detector, as the frequencies [Hz] and the one-sided PSD [1 / Hz].

    The aLIGO curve (LIGO-T1800044-v5) is used for both LIGO detectors. The files hold the amplitude spectral density.
    """
    f, asd = np.loadtxt(PSD / DESIGN[det], unpack=True)
    return f, asd ** 2


class Simulator:
    """Simulate the data of an event for signals of given parameters.

    Args:
        event: the event (a ``gwsl.data.Event``) whose settings are kept.
    """

    def __init__(self, event):
        s = event.settings
        self.event = event
        start = s["trigger_time"] + s["post_trigger_duration"] - s["duration"]
        self.rate = s["sampling_frequency"]
        self.n = round(s["duration"] * self.rate)
        self.t_start = start
        self.df = 1 / s["duration"]
        self.f = np.fft.rfftfreq(self.n, 1 / self.rate)
        f_min = min(s["f_min"][det] for det in event.detectors)
        self.on = self.f >= f_min - RAMP
        x = np.clip((self.f[self.on] - f_min + RAMP) / RAMP, 0, 1)
        self.taper = 0.5 * (1 - np.cos(np.pi * x))
        self.psd = {}
        for det in event.detectors:
            f, s_n = design_psd(det)
            inside = (self.f >= f[0]) & (self.f <= f[-1]) & (self.f > 0) & (self.f < self.rate / 2)
            self.psd[det] = np.where(inside, np.exp(np.interp(np.log(np.where(self.f > 0, self.f, 1.0)), np.log(f),
                                                              np.log(s_n))), 0.0)
        self.gmst = sidereal_time(s["trigger_time"])
        self.dets = [detector(det) for det in event.detectors]
        self.t_trigger = s["trigger_time"] - start
        self._signal = jax.jit(self._signal_fn)

    def _signal_fn(self, p, phase):
        f = jnp.asarray(self.f[self.on])
        h_plus, h_cross = phenomd(f, p["M_c"], p["q"], p["chi_1"], p["chi_2"], p["d_L"], p["iota"],
                                  self.event.settings["f_ref"])
        h_plus, h_cross = (h * jnp.exp(1j * phase) * self.taper for h in (h_plus, h_cross))
        out = []
        for det in self.dets:
            f_plus, f_cross, delay = response(det, p["ra"], p["dec"], p["psi"], self.gmst + OMEGA_EARTH * p["t_c"])
            out.append(project(f, h_plus, h_cross, f_plus, f_cross, self.t_trigger + p["t_c"] + delay))
        return jnp.stack(out)

    def signal(self, parameters, phase):
        """The signal in each detector on the frequencies of the segment, in strain / Hz."""
        h = np.asarray(self._signal({k: jnp.asarray(v) for k, v in parameters.items()}, phase))
        out = {}
        for det, h_det in zip(self.event.detectors, h, strict=True):
            out[det] = np.zeros(len(self.f), complex)
            out[det][self.on] = h_det
        return out

    def noise(self, rng):
        """A realisation of the noise in each detector on the frequencies of the segment, in strain / Hz."""
        out = {}
        for det in self.event.detectors:
            sigma = np.sqrt(self.psd[det] / (4 * self.df))
            out[det] = sigma * (rng.standard_normal(len(self.f)) + 1j * rng.standard_normal(len(self.f)))
        return out

    def event_with(self, parameters, phase, rng):
        """A copy of the event with the strain of a signal in noise, and the design PSD.

        Args:
            parameters: the physical parameters of the signal (as for the likelihood).
            phase: the phase of the signal [rad].
            rng: the random number generator of the noise.
        """
        h, n = self.signal(parameters, phase), self.noise(rng)
        strain = {det: (np.fft.irfft((h[det] + n[det]) * self.rate, self.n), self.t_start, self.rate)
                  for det in self.event.detectors}
        psd = {det: (self.f, np.where(self.psd[det] > 0, self.psd[det], np.inf)) for det in self.event.detectors}
        return replace(self.event, strain=strain, psd=psd, info={**self.event.info, "simulated": True})


def optimal_snr(simulator, parameters):
    """The optimal network signal-to-noise ratio of a signal in the band of the analysis, without the window."""
    s = simulator.event.settings
    h = simulator.signal(parameters, 0.0)
    rho2 = 0.0
    for det in simulator.event.detectors:
        band = (simulator.f >= s["f_min"][det]) & (simulator.f <= s["f_max"][det])
        rho2 += 4 * simulator.df * np.sum(np.abs(h[det][band]) ** 2 / simulator.psd[det][band])
    return float(np.sqrt(rho2))


def draw_set(event, n, snr_min=SNR_MIN, seed=SEED, log=print):
    """Draw a set of injections for an event.

    Draws come from the prior of the event in order, each with its own phase and noise (seeded from ``seed`` and the
    number of the draw), and the first ``n`` whose search signal-to-noise ratio is at least ``snr_min`` are kept.

    Returns:
        The kept injections, and a record of every draw: its number, physical parameters, phase, optimal and search
        signal-to-noise ratios, and whether it was kept. An injection is rebuilt from its record with ``rebuild``.
    """
    s = event.settings
    prior = Prior(lvk_bounds(event.priors, s["trigger_time"]), event.detectors, sidereal_time(s["trigger_time"]))
    simulator = Simulator(event)
    bank = template_bank(prior.bounds.M_c, prior.bounds.q_min)
    to_physical = jax.jit(jax.vmap(prior.to_physical))
    draws, kept, i = [], [], 0
    while len(kept) < n:
        batch = prior.sample(np.random.default_rng([seed, 0, i]), 256)
        physical = {k: np.asarray(v) for k, v in to_physical({k: jnp.asarray(v) for k, v in batch.items()}).items()}
        for j in range(256):
            record = _draw(simulator, bank, {k: float(v[j]) for k, v in physical.items()}, seed, i + j, snr_min)
            draws.append(record)
            if record["kept"]:
                kept.append(record)
                if log is not None:
                    log(f"draw {record['draw']}: kept ({len(kept)} of {n}), search SNR {record['snr_search']:.1f}")
                if len(kept) == n:
                    break
        i += 256
    return kept, draws


def _draw(simulator, bank, parameters, seed, i, snr_min):
    rng = np.random.default_rng([seed, 1, i])
    phase = 2 * np.pi * rng.random()
    event = simulator.event_with(parameters, phase, rng)
    s = event.settings
    fd = frequency_domain(event)
    rho2, _ = matched_filter(fd, event.detectors, s["trigger_time"] - fd.t_start, s["f_ref"])(*bank)
    snr = float(np.sqrt(np.max(np.asarray(rho2).sum(axis=1))))
    return {"draw": i, "parameters": parameters, "phase": phase, "snr_optimal": optimal_snr(simulator, parameters),
            "snr_search": snr, "kept": snr >= snr_min}


_SIMULATOR = []           # the simulator of the last event, reused by ``rebuild`` with its compiled signal


def rebuild(event, record, seed=SEED):
    """The simulated event of a draw, from its record (see ``draw_set``)."""
    if not _SIMULATOR or _SIMULATOR[0].event is not event:
        _SIMULATOR[:] = [Simulator(event)]
    rng = np.random.default_rng([seed, 1, record["draw"]])
    rng.random()
    return _SIMULATOR[0].event_with(record["parameters"], record["phase"], rng)
