"""Simulated signals in Gaussian noise, for testing the analysis on sources whose parameters are known.

An injection is a copy of a real event in which only the data change: the strain is a signal drawn from the prior of
the event plus Gaussian noise of a design sensitivity, and the PSD is that design sensitivity. Everything else (the
trigger time, the segment, the window, the band, the prior and the settings of the analysis) is that of the event, so
that the injection is analysed exactly as the event is, by the same code.

The signal is the model of the exact likelihood of the waveform (IMRPhenomD by default) projected onto each detector, at
the parameters of the draw and with a phase drawn uniformly, which the likelihood marginalises over: for the
aligned-spin models (``gwsl.waveforms.WAVEFORMS``) the phase multiplies the whole waveform, and for
IMRPhenomXPHM-SpinTaylor (``gwsl.xphm_st``) each mode by exp(i m' phase), as in the likelihood. It is built on the frequencies of the
segment from half a hertz below the band, where it is switched on with a half-cosine, up to the Nyquist frequency.
Each detector's signal is multiplied by an independent draw from its calibration prior before adding noise.
The noise has independent real and imaginary parts in each frequency bin, with variance S / (4 df) each, wherever the
design curve is defined (aLIGO for the LIGO detectors, AdV for Virgo). Both are transformed to a time series of the length, sampling rate and start of the segment.

A set of injections is selected as a search would select candidates: we keep the draws whose network signal-to-noise
ratio, as found by the search of the pipeline (``gwsl.search``, with the bank and filter of the waveform in
``gwsl.rungs.SETTINGS``) on the simulated data, is at least ``SNR_MIN``. The draws come from the prior of the waveform
(``gwsl.run.prior_of``).
"""
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .calibration import event_calibration, factor, spline_basis
from .data import frequency_domain
from .detectors import OMEGA_EARTH, detector, project, response, sidereal_time
from .search import matched_filter, template_bank
from .waveforms import WAVEFORMS

PSD = Path(__file__).parent / "psd"
DESIGN = {"H1": "LIGO-T1800044-v5-aLIGO_DESIGN.txt", "L1": "LIGO-T1800044-v5-aLIGO_DESIGN.txt",
          "V1": "LIGO-P1200087-v42-AdV_DESIGN.txt"}
SNR_MIN = 12.0         # the smallest network signal-to-noise ratio of the search for a draw to be kept
RAMP = 0.5             # the width of the half-cosine that switches the signal on below the band [Hz]
SEED = 20261130        # the root of every random stream of a set


def design_psd(det):
    """The design sensitivity of a detector, as the frequencies [Hz] and the one-sided PSD [1 / Hz].

    The aLIGO curve (LIGO-T1800044-v5) is used for both LIGO detectors, and the AdV curve (LIGO-P1200087-v42, as
    bilby has it) for Virgo. The files hold the amplitude spectral density.
    """
    f, asd = np.loadtxt(PSD / DESIGN[det], unpack=True)
    return f, asd ** 2


class Simulator:
    """Simulate the data of an event for signals of given parameters.

    Args:
        event: the event (a ``gwsl.data.Event``) whose settings are kept.
        waveform: the waveform model of the signal, one of ``gwsl.waveforms.WAVEFORMS`` or
            "IMRPhenomXPHM-SpinTaylor".
    """

    def __init__(self, event, waveform="IMRPhenomD"):
        s = event.settings
        self.event, self.waveform = event, waveform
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
        if waveform == "IMRPhenomXPHM-SpinTaylor":
            from .run import prior_of, spintaylor_settings

            f_on = self.f[self.on]
            self.static = spintaylor_settings(prior_of(event, waveform).bounds, float(f_on[0]), s["f_ref"], self.df,
                                              float(f_on[-1]))
        elif waveform not in WAVEFORMS:
            raise NotImplementedError(f"injections of {waveform} are not simulated")
        self._signal = jax.jit(self._signal_fn)
        self._calibration_prior = None
        self._calibration_bases = {}

    def draw_calibration(self, seed, i):
        """Draw independent amplitude and phase nodes per detector in fractional units and radians.

        Stream 2 leaves the source, phase and noise streams unchanged. Store absolute node values,
        including prior means, in JSON-compatible form.
        """
        if self._calibration_prior is None:
            self._calibration_prior = event_calibration(self.event)
        rng = np.random.default_rng([seed, 2, i])
        nodes = {}
        for det in self.event.detectors:
            p = self._calibration_prior[det]
            nodes[det] = {"f": p["f"].tolist(),
                          "amplitude": rng.normal(p["mu_A"], p["sigma_A"]).tolist(),
                          "phase": rng.normal(p["mu_phi"], p["sigma_phi"]).tolist()}
        return nodes

    def apply_calibration(self, h, calibration):
        """Return K(f) h(f), holding K constant outside the node range as in the likelihood."""
        if set(calibration) != set(self.event.detectors):
            raise ValueError("calibration and event detectors differ")
        out = {}
        for det in self.event.detectors:
            nodes = calibration[det]
            f, amp, phase = (np.asarray(nodes[k], float) for k in ("f", "amplitude", "phase"))
            if (f.ndim != 1 or f.size < 4 or amp.shape != f.shape or phase.shape != f.shape
                    or not np.isfinite([f, amp, phase]).all() or f[0] <= 0 or not (np.diff(f) > 0).all()):
                raise ValueError(f"invalid calibration nodes for {det}")
            key = tuple(f)
            if key not in self._calibration_bases:
                self._calibration_bases[key] = spline_basis(self.f[self.on], f)
            out[det] = h[det].copy()
            out[det][self.on] *= factor(self._calibration_bases[key], amp, phase)
        return out

    def _polarisations(self, f, p, phase):
        """h_+ and h_x at the frequencies f, for the reference phase ``phase``, and whether the waveform could be
        computed."""
        f_ref = self.event.settings["f_ref"]
        if self.waveform in WAVEFORMS:
            h_plus, h_cross = WAVEFORMS[self.waveform](f, p, f_ref)
            return h_plus * jnp.exp(1j * phase), h_cross * jnp.exp(1j * phase), jnp.array(True)
        from . import xphm_st
        from .prior import component_masses, lal_frame_spins

        iota, chi_1, chi_2 = lal_frame_spins(p, f_ref)
        m_1, m_2 = component_masses(p["M_c"], p["q"])
        h, t_plus, t_cross, ok = xphm_st.mode_pieces(m_1, m_2, chi_1, chi_2, p["d_L"], iota, 0.0, f, f_ref,
                                                     float(self.f[self.on][0]), self.df,
                                                     **self.static)
        h = h * jnp.exp(1j * phase * jnp.asarray(xphm_st.M_PRIME))[:, None]
        return jnp.sum(h * t_plus, axis=0), jnp.sum(h * t_cross, axis=0), ok

    def _signal_fn(self, p, phase):
        f = jnp.asarray(self.f[self.on])
        h_plus, h_cross, ok = self._polarisations(f, p, phase)
        h_plus, h_cross = (h * self.taper for h in (h_plus, h_cross))
        out = []
        for det in self.dets:
            f_plus, f_cross, delay = response(det, p["ra"], p["dec"], p["psi"], self.gmst + OMEGA_EARTH * p["t_c"])
            out.append(project(f, h_plus, h_cross, f_plus, f_cross, self.t_trigger + p["t_c"] + delay))
        return jnp.stack(out), ok

    def signal(self, parameters, phase):
        """The signal in each detector on the frequencies of the segment, in strain / Hz."""
        h, ok = self._signal({k: jnp.asarray(v) for k, v in parameters.items()}, phase)
        h = np.asarray(h)
        if not bool(ok) or not np.all(np.isfinite(h)):
            raise ValueError(f"the {self.waveform} signal could not be computed at {parameters}")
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

    def event_with(self, parameters, phase, rng, calibration=None):
        """A copy of the event with the strain of a signal in noise, and the design PSD.

        Args:
            parameters: the physical parameters of the signal (as for the likelihood).
            phase: the phase of the signal [rad].
            rng: the random number generator of the noise.
            calibration: absolute calibration nodes per detector, or None for a nominal response.
        """
        h = self.signal(parameters, phase)
        if calibration is not None:
            h = self.apply_calibration(h, calibration)
        return self._event_from_signal(h, rng)

    def _event_from_signal(self, h, rng):
        """Add independent noise after calibration, before the analysis windows the time-domain data."""
        n = self.noise(rng)
        strain = {det: (np.fft.irfft((h[det] + n[det]) * self.rate, self.n), self.t_start, self.rate)
                  for det in self.event.detectors}
        psd = {det: (self.f, np.where(self.psd[det] > 0, self.psd[det], np.inf)) for det in self.event.detectors}
        return replace(self.event, strain=strain, psd=psd, info={**self.event.info, "simulated": True})


def optimal_snr(simulator, parameters, phase=0.0, calibration=None):
    """The optimal network signal-to-noise ratio of a signal in the band of the analysis, without the window, where the
    design curve is defined (not at the Nyquist frequency)."""
    h = simulator.signal(parameters, phase)
    if calibration is not None:
        h = simulator.apply_calibration(h, calibration)
    return _network_snr(simulator, h)


def _network_snr(simulator, h):
    s = simulator.event.settings
    rho2 = 0.0
    for det in simulator.event.detectors:
        band = (simulator.f >= s["f_min"][det]) & (simulator.f <= s["f_max"][det]) & (simulator.psd[det] > 0)
        rho2 += 4 * simulator.df * np.sum(np.abs(h[det][band]) ** 2 / simulator.psd[det][band])
    return float(np.sqrt(rho2))


def draw_set(event, n, snr_min=SNR_MIN, seed=SEED, log=print, waveform="IMRPhenomD", first=0, n_draws=None):
    """Draw a set of injections for an event.

    Draws come from the prior of the event for the waveform in order, each with its own phase and noise (seeded from ``seed`` and the
    number of the draw), and the first ``n`` whose search signal-to-noise ratio is at least ``snr_min`` are kept.

    Returns:
        The kept injections, and a record of every draw: its number, physical parameters, phase, calibration, optimal and search
        signal-to-noise ratios, and whether it was kept. An injection is rebuilt from its record with ``rebuild``.

    The draws come in batches of 256, each seeded by its first draw, so that a long set can be drawn in pieces: with
    ``first`` (a multiple of 256) and ``n_draws``, only the draws from ``first`` to ``first + n_draws`` are made, and
    joining the pieces in order gives the draws of the whole set.
    """
    from .run import prior_of
    from .rungs import SETTINGS

    prior = prior_of(event, waveform)
    simulator = Simulator(event, waveform)
    search = SETTINGS.get(waveform, SETTINGS["IMRPhenomD"])      # the precessing models start from IMRPhenomD's search
    bank = template_bank(prior.bounds.M_c, prior.bounds.q_min, **search["bank"])
    to_physical = jax.jit(jax.vmap(prior.to_physical))
    if first % 256:
        raise ValueError("a piece of a set starts at a multiple of 256 draws")
    last = np.inf if n_draws is None else first + n_draws
    draws, kept, i = [], [], first
    while len(kept) < n and i < last:
        batch = prior.sample(np.random.default_rng([seed, 0, i]), 256)
        physical = {k: np.asarray(v) for k, v in to_physical({k: jnp.asarray(v) for k, v in batch.items()}).items()}
        for j in range(min(256, last - i)):
            record = _draw(simulator, bank, search["filter"], {k: float(v[j]) for k, v in physical.items()}, seed,
                           i + j, snr_min)
            draws.append(record)
            if record["kept"]:
                kept.append(record)
                if log is not None:
                    log(f"draw {record['draw']}: kept ({len(kept)} of {n}), search SNR {record['snr_search']:.1f}")
                if len(kept) == n:
                    break
        i += 256
    return kept, draws


def _draw(simulator, bank, search, parameters, seed, i, snr_min):
    rng = np.random.default_rng([seed, 1, i])
    phase = 2 * np.pi * rng.random()
    calibration = simulator.draw_calibration(seed, i)
    h = simulator.apply_calibration(simulator.signal(parameters, phase), calibration)
    event = simulator._event_from_signal(h, rng)
    s = event.settings
    fd = frequency_domain(event)
    rho2, _ = matched_filter(fd, event.detectors, s["trigger_time"] - fd.t_start, s["f_ref"], **search)(*bank)
    snr = float(np.sqrt(np.max(np.asarray(rho2).sum(axis=1))))
    return {"draw": i, "parameters": parameters, "phase": phase, "calibration": calibration,
            "snr_optimal": _network_snr(simulator, h),
            "snr_search": snr, "kept": snr >= snr_min}


_SIMULATOR = []           # the simulator of the last event and waveform, reused by ``rebuild`` with its compiled signal


def rebuild(event, record, seed=SEED, waveform="IMRPhenomD", simulator=None):
    """The simulated event of a draw, from its record (see ``draw_set``), for the waveform of its set; a
    ``Simulator`` of that event and waveform can be passed, and otherwise that of the last call is reused."""
    if simulator is None:
        if not _SIMULATOR or _SIMULATOR[0].event is not event or _SIMULATOR[0].waveform != waveform:
            _SIMULATOR[:] = [Simulator(event, waveform)]
        simulator = _SIMULATOR[0]
    rng = np.random.default_rng([seed, 1, record["draw"]])
    rng.random()
    return simulator.event_with(record["parameters"], record["phase"], rng, record["calibration"])
