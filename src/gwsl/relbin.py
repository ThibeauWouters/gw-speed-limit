"""The likelihood with relative binning (Zackay, Dai & Venumadhav 2018).

For any waveform h close to a fiducial waveform h_0, the ratio r(f) = h(f) / h_0(f) varies slowly with frequency,
even though h and h_0 themselves oscillate rapidly. Splitting the band into bins within which r is close to linear,

    r(f) = r_0 + r_1 (f - f_b),    with f_b the centre of the bin,

the inner products of the likelihood become sums over the bins of r_0 and r_1, which only need the waveform at the
edges of the bins, times *summary data* that are computed once from the data and the fiducial:

    <d | h> = sum_b [ r_0 A_0 + r_1 A_1 ],    <h | h> = sum_b [ B_0 |r_0|^2 + 2 B_1 Re(r_0^* r_1) + B_2 |r_1|^2 ],

with A_n = 4 df sum_{f in b} d^* h_0 (f - f_b)^n / S_n and B_n = 4 df sum_{f in b} |h_0|^2 (f - f_b)^n / S_n.

The fiducial only needs to be known up to a constant complex factor in each detector, i.e. its intrinsic parameters
(chirp mass, mass ratio and spins, and tidal deformabilities for a neutron star) and its arrival time in each
detector, which is what the search gives (see ``gwsl.search``).
"""
from functools import partial
from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np

from .detectors import OMEGA_EARTH, detector, project, response, sidereal_time
from .likelihood import log_i0
from .waveforms import WAVEFORMS

EPSILON = 0.5          # the largest change of the phase difference between any two waveforms within one bin [rad]


def bin_edges(f, epsilon=EPSILON, df_max=None):
    """The indices of the edges of the bins in the frequencies f.

    Following Zackay, Dai & Venumadhav (2018), the phase difference between two waveforms is bounded by a sum of
    post-Newtonian power laws f^gamma, each of which changes by at most 2 pi over the band, and a new bin starts
    whenever this bound has grown by ``epsilon`` since the start of the previous bin. If ``df_max`` is given, bins
    wider than ``df_max`` [Hz] are split evenly; this is needed for tidal waveforms, whose phase at high frequencies
    changes faster than the power laws allow.
    """
    gammas = np.array([-5 / 3, -2 / 3, 1.0, 5 / 3, 7 / 3])
    f_star = np.where(gammas < 0, f[0], f[-1])
    bound = np.sum(2 * np.pi * np.sign(gammas)[:, None] * (f[None, :] / f_star[:, None]) ** gammas[:, None], axis=0)
    bound = np.abs(bound - bound[0])
    n_bins = int(np.ceil(bound[-1] / epsilon))
    edges = np.unique(np.searchsorted(bound, np.linspace(0, bound[-1], n_bins + 1)).clip(0, len(f) - 1))
    edges = edges if edges[-1] == len(f) - 1 else np.append(edges, len(f) - 1)
    if df_max is None:
        return edges
    out = [edges[0]]
    for a, b in pairwise(edges):
        out += list(np.unique(np.round(np.linspace(a, b, int(np.ceil((f[b] - f[a]) / df_max)) + 1)).astype(int))[1:])
    return np.array(out)


@partial(jax.jit, static_argnames="waveform")
def _face_on(f, fiducial, f_ref, waveform):
    return WAVEFORMS[waveform](f, {**fiducial, "d_L": 1.0, "iota": 0.0}, f_ref)[0]


def fiducial_waveform(f, fiducial, t_detector, f_ref, waveform="IMRPhenomD"):
    """The fiducial waveform in one detector, up to a constant complex factor: the (2, 2) mode of the model at unit
    distance, face on, arriving at ``t_detector`` after the start of the segment."""
    h_0 = _face_on(jnp.asarray(f), {k: float(v) for k, v in fiducial.items()}, f_ref, waveform)
    return np.asarray(h_0) * np.exp(-2j * np.pi * f * t_detector)


def summary_data(fd, detectors, fiducial, t_detectors, f_ref, edges, waveform="IMRPhenomD"):
    """The summary data of each detector for a fiducial, and the fiducial waveform at the edges of the bins.

    Args:
        fd: the data in the frequency domain (a ``gwsl.data.FrequencyData``).
        detectors: the names of the detectors.
        fiducial: the intrinsic parameters of the fiducial (see ``gwsl.waveforms.INTRINSIC``).
        t_detectors: the arrival time of the fiducial in each detector, relative to the start of the segment [s].
        f_ref: the reference frequency of the waveform [Hz].
        edges: the indices of the edges of the bins (from ``bin_edges``).
        waveform: the name of the model in ``gwsl.waveforms.WAVEFORMS``.
    """
    f = fd.f
    n_bins = len(edges) - 1
    which = np.clip(np.searchsorted(f[edges], f, side="right") - 1, 0, n_bins - 1)
    f_rel = f - 0.5 * (f[edges[:-1]] + f[edges[1:]])[which]

    def binsum(x):
        return np.bincount(which, x.real, n_bins) + 1j * np.bincount(which, x.imag, n_bins)

    out = {}
    for det in detectors:
        h_0 = fiducial_waveform(f, fiducial, t_detectors[det], f_ref, waveform)
        w = 4 * fd.df / fd.psd[det]
        a = np.conj(fd.data[det]) * w * h_0
        b = w * np.abs(h_0) ** 2
        out[det] = {"A0": binsum(a), "A1": binsum(a * f_rel), "B0": binsum(b).real, "B1": binsum(b * f_rel).real,
                    "B2": binsum(b * f_rel ** 2).real, "h_0": h_0[edges]}
    return out


def binned_likelihood(fd, detectors, trigger_time, f_ref, fiducial, t_detectors, epsilon=EPSILON, df_max=None,
                      waveform="IMRPhenomD"):
    """Build the log likelihood of a waveform model, marginalised over the phase, with relative binning around a
    fiducial.

    The arguments and the returned function are those of ``gwsl.likelihood.phase_marginalised_likelihood``, together
    with the fiducial and its arrival times (see ``summary_data``) and the bins (see ``bin_edges``).
    """
    edges = bin_edges(fd.f, epsilon, df_max)
    f_e = jnp.asarray(fd.f[edges])
    f_lo, f_hi = f_e[:-1], f_e[1:]
    s = summary_data(fd, detectors, fiducial, t_detectors, f_ref, edges, waveform)
    model = WAVEFORMS[waveform]
    s = {det: {k: jnp.asarray(v) for k, v in s[det].items()} for det in detectors}
    dets = [detector(name) for name in detectors]
    gmst = sidereal_time(trigger_time)
    t_trigger = trigger_time - fd.t_start

    def log_likelihood(p):
        h_plus, h_cross = model(f_e, p, f_ref)
        d_h, h_h = 0.0, 0.0
        for det in dets:
            f_plus, f_cross, delay = response(det, p["ra"], p["dec"], p["psi"], gmst + OMEGA_EARTH * p["t_c"])
            h = project(f_e, h_plus, h_cross, f_plus, f_cross, t_trigger + p["t_c"] + delay)
            h_0 = s[det.name]["h_0"]
            r = jnp.where(jnp.abs(h_0) > 0, h / jnp.where(jnp.abs(h_0) > 0, h_0, 1.0), 0.0)
            r_0, r_1 = 0.5 * (r[1:] + r[:-1]), (r[1:] - r[:-1]) / (f_hi - f_lo)
            x = s[det.name]
            d_h = d_h + jnp.sum(r_0 * x["A0"] + r_1 * x["A1"])
            h_h = h_h + jnp.sum(x["B0"] * jnp.abs(r_0) ** 2 + 2 * x["B1"] * jnp.real(jnp.conj(r_0) * r_1)
                                + x["B2"] * jnp.abs(r_1) ** 2)
        return log_i0(jnp.abs(d_h)) - 0.5 * h_h

    log_likelihood.n_bins = len(edges) - 1
    return log_likelihood
