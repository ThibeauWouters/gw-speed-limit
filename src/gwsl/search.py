"""A matched-filter search, which finds a first estimate of the signal from the data alone.

Relative binning needs a fiducial waveform close to the signal, and in a catalogue analysis nothing is known about
the signal beforehand other than the trigger time. We therefore filter the data with a small bank of IMRPhenomD
templates of the dominant mode, over arrival times within a short window around the trigger time in each detector,
and keep the template with the largest network signal-to-noise ratio, together with its arrival time in each
detector. The bank is coarse, since the fiducial only has to be good enough for a first round of sampling, after which
it is refitted (see ``gwsl.relbin``).

For a template h of unit distance and the data d, the signal-to-noise ratio maximised over the phase, as a function of
the arrival time t, is

    rho^2(t) = |<d | h e^{-2 pi i f t}>|^2 / <h | h>,

and all arrival times are computed at once with an inverse FFT.

The network SNR can be formed in two ways. In the first, each detector's rho^2 is maximised on its own over arrival
times within ``WINDOW`` of the trigger time, and the maxima are summed; this is enough to find a fiducial for an event
whose prior is known. In the second, the coincident search (``coincident=True``), the arrival times must be those of
one signal: for an arrival time t in the first detector (the reference), within ``COINCIDENT_WINDOW`` of the trigger
time, the network SNR is

    rho^2(t) = rho_ref^2(t) + sum_k max_{|t' - t| <= D_k} rho_k^2(t'),

with D_k the light travel time between the reference detector and detector k plus ``COINCIDENT_SLACK``, and it is
maximised over t. Without it, noise peaks at arrival times no signal could have add up, and templates that match only
noise come close to the loudest; this matters when the candidates of the search set the chirp-mass prior
(``gwsl.rungs.search_mc_range``).
"""
import warnings
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .detectors import C, detector
from .waveforms import phenomd

BANK_STEP = 0.01                   # spacing of the bank in ln M_c
BANK_Q = (1.0, 0.5, 0.25)          # mass ratios of the bank
BANK_CHI = (-0.2, 0.15, 0.5)       # spins of the bank (the same for both black holes)
WINDOW = 0.15                      # largest offset of the arrival time from the trigger time in each detector [s]
# The coincident search: the arrival times in the reference detector reach as far as the prior of the arrival time at
# the centre of the Earth (0.1 s from the trigger time) plus the largest delay to a detector, with 1 ms to spare
COINCIDENT_WINDOW = 0.1 + float(np.linalg.norm(detector("H1").vertex)) / C + 1e-3
COINCIDENT_SLACK = 0.005           # allowed offset beyond the light travel time between two detectors [s]


@dataclass
class Trigger:
    """The loudest template of the search.

    Attributes:
        M_c, q, chi: its chirp mass [solar masses], mass ratio and (equal, aligned) spins.
        snr: the network signal-to-noise ratio, i.e. the square root of the sum over detectors of rho^2.
        snr_detectors: the signal-to-noise ratio in each detector.
        t_detectors: the arrival time in each detector, relative to the start of the segment [s].
        n_templates: the number of templates in the bank.
    """

    M_c: float
    q: float
    chi: float
    snr: float
    snr_detectors: dict
    t_detectors: dict
    n_templates: int


def template_bank(M_c_range, q_min=0.0, step=BANK_STEP, q=BANK_Q, chi=BANK_CHI):
    """A bank evenly spaced in ln M_c within ``M_c_range``, on a grid of mass ratios above ``q_min`` and equal spins.

    Returns:
        The chirp mass, mass ratio and spin of each template, as three arrays.
    """
    M_c = np.clip(np.exp(np.arange(np.log(M_c_range[0]), np.log(M_c_range[1]), step)), *M_c_range)
    grid = np.meshgrid(M_c, [x for x in q if x >= q_min], chi, indexing="ij")
    return tuple(g.ravel() for g in grid)


def matched_filter(fd, detectors, t_trigger, f_ref, window=None, f_max=None, batch=None, single=False,
                   coincident=False):
    """Build the matched filter of the data of an event.

    Args:
        fd: the data in the frequency domain (a ``gwsl.data.FrequencyData``).
        detectors: the names of the detectors; with ``coincident``, the first is the reference detector.
        t_trigger: the trigger time relative to the start of the segment [s].
        f_ref: the reference frequency of the waveform [Hz].
        window: the largest offset of the arrival time from the trigger time [s] (in the reference detector with
            ``coincident``), by default ``WINDOW`` (``COINCIDENT_WINDOW`` with ``coincident``).
        f_max: the highest frequency used by the filter [Hz], by default that of the band.
        batch: the number of templates filtered at once, by default all of them; a long segment needs fewer at once
            to fit in memory.
        single: if True, the filter is computed in single precision (the templates, the products with the data and
            the inverse FFT), with the data weighted in double precision first; it is traced with JAX's 64-bit types
            switched off, as the likelihood of ``gwsl.relbin.float32_binned_likelihood`` is.
        coincident: if True, the network SNR of the coincident search (see above), and each detector's rho^2 and
            arrival time are those at its peak.

    Returns:
        A function of arrays of chirp masses, mass ratios and spins (one template each), which returns for each
        template and detector the largest rho^2 within the window and the arrival time at which it is reached, relative
        to the start of the segment [s]. The data enter the compiled filter as arguments, so that filters of data of
        the same shape (e.g. many simulated signals) share one compilation.
    """
    keep = slice(None) if f_max is None else fd.f <= f_max
    f = fd.f[keep]
    n_fft = 1 << int(np.ceil(np.log2(len(f))))
    t = np.arange(n_fft) / (n_fft * fd.df)                           # arrival times, periodic over the segment
    offset = (t - t_trigger + 0.5 / fd.df) % (1 / fd.df) - 0.5 / fd.df
    window = (COINCIDENT_WINDOW if coincident else WINDOW) if window is None else window
    inside = np.abs(offset) <= window
    weight = np.stack([4 * fd.df / fd.psd[det][keep] for det in detectors])
    data = np.stack([fd.data[det][keep] for det in detectors]) * weight
    start, coincidence = _coincidence(detectors, inside, n_fft * fd.df) if coincident else (0, None)
    if not single:
        args = (jnp.asarray(f), jnp.asarray(weight), jnp.asarray(data), jnp.asarray(inside), start, f_ref)

        def double_filter(M_c, q, chi):
            rho2, index = _filter(*args, M_c, q, chi, n_fft=n_fft,
                                  batch=batch or _batch(len(M_c), len(detectors), n_fft), coincidence=coincidence)
            return rho2, jnp.asarray(t)[index]

        return double_filter

    # rho^2 is unchanged by dividing the weights by c and the weighted data by sqrt(c), and by any scale of the
    # template, which keeps them within the range of single precision
    c = weight.max()
    weight, data = weight / c, data / np.sqrt(c)

    def single_filter(M_c, q, chi):
        with jax.enable_x64(False), warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Explicitly requested dtype float64")
            # the index of the arrival time rather than the time itself, which is looked up in double precision
            args = (jnp.asarray(f, jnp.float32), jnp.asarray(weight, jnp.float32), jnp.asarray(data, jnp.complex64),
                    jnp.asarray(inside), np.int32(start), np.float32(f_ref))
            template = (jnp.asarray(x, jnp.float32) for x in (M_c, q, chi))
            rho2, index = _filter(*args, *template, n_fft=n_fft, batch=batch or _batch(len(M_c), len(detectors), n_fft),
                                  normalise=True, coincidence=coincidence)
        return rho2.astype(jnp.float64), jnp.asarray(t)[index]

    return single_filter


def _coincidence(detectors, inside, rate):
    """The settings of the coincident search: the index of the first arrival time in the reference detector
    (``inside``, which must not wrap around the segment), and, fixed for the data of a given shape and detectors so that
    events share one compilation, a number of arrival times that covers the window and, for each detector, the
    half-width of its coincidence window in samples of the FFT (``rate`` per second), ceil((|r_ref - r_k| / c +
    COINCIDENT_SLACK) rate), 0 for the reference."""
    index = np.flatnonzero(inside)
    start = int(index[0])
    assert index[-1] - start + 1 == len(index), "the window of the coincident search wraps around the segment"
    n = int(np.ceil(2 * COINCIDENT_WINDOW * rate)) + 2
    ref = detector(detectors[0]).vertex
    widths = (0,) + tuple(int(np.ceil((np.linalg.norm(ref - detector(d).vertex) / C + COINCIDENT_SLACK) * rate))
                          for d in detectors[1:])
    assert len(index) <= n and start - max(widths) >= 0 and start + n + max(widths) <= len(inside), \
        "the coincidence windows reach beyond the segment"
    return start, (n, widths)


FILTER_MEMORY = 2 ** 31    # the bytes that the templates filtered at once may take on the device, about 2 GiB


def _batch(n_templates, n_detectors, n_fft):
    """The number of templates to filter at once: all of them if they fit in ``FILTER_MEMORY``, at 32 bytes for each
    detector and time of each template (the products with the data and their transforms), and otherwise as many as
    fit. The templates are filtered independently, so the batches do not change the result; a long segment with a high
    highest frequency (e.g. 16 s up to 3584 Hz with three detectors) would otherwise need more than 10 GiB."""
    per_template = 32 * n_detectors * n_fft
    return None if n_templates * per_template <= FILTER_MEMORY else max(1, FILTER_MEMORY // per_template)


@partial(jax.jit, static_argnames=("n_fft", "batch", "normalise", "coincidence"))
def _filter(f, weight, data, inside, start, f_ref, M_c, q, chi, n_fft, batch, normalise=False, coincidence=None):
    """rho^2 of each template and detector and the index of its arrival time (see ``matched_filter``)."""
    def one(M_c, q, chi):
        h, _ = phenomd(f, M_c, q, chi, chi, 1.0, 0.0, f_ref)         # face-on: h_+ is the (2, 2) mode alone
        if normalise:                                                 # to its largest amplitude
            h = h / jnp.max(jnp.abs(h))
        norm = jnp.sum(weight * jnp.abs(h) ** 2, axis=1)
        x = jnp.zeros((len(data), n_fft), data.dtype).at[:, : len(f)].set(jnp.conj(h) * data)
        # a template with no power in a detector's band (e.g. one that ends below it) counts zero there
        r = jnp.where(norm[:, None] > 0, jnp.abs(n_fft * jnp.fft.ifft(x, axis=1)) ** 2 / norm[:, None], 0.0)
        if coincidence is None:                                       # each detector on its own
            r = jnp.where(inside, r, -1.0)
            return jnp.max(r, axis=1), jnp.argmax(r, axis=1)
        return _coincident(r, inside, start, *coincidence)

    if batch is None:
        return jax.vmap(one)(M_c, q, chi)
    return jax.lax.map(lambda x: one(*x), (M_c, q, chi), batch_size=batch)


def _coincident(r, inside, start, n, widths):
    """The coincident network SNR of one template from its rho^2 in each detector ``r`` (detectors, times): the
    reference detector's rho^2 at each of its arrival times (those of ``inside``, among the ``n`` from ``start``), plus
    each other detector's largest rho^2 within ``widths`` samples of it, maximised over the arrival times. Returns each
    detector's rho^2 at that peak and the index of its arrival time (the first of equal values)."""
    pad = max(widths)
    near = jax.lax.dynamic_slice_in_dim(r, start - pad, n + 2 * pad, axis=1)    # the arrival times that can take part
    nearest = [jax.lax.reduce_window(near[k, pad - w:pad + n + w], jnp.array(-jnp.inf, r.dtype), jax.lax.max,
                                     (2 * w + 1,), (1,), "VALID") for k, w in enumerate(widths)]
    network = jnp.where(jax.lax.dynamic_slice_in_dim(inside, start, n), sum(nearest), -jnp.inf)
    i = jnp.argmax(network)
    rho2, index = [], []
    for k, w in enumerate(widths):
        around = jax.lax.dynamic_slice_in_dim(near[k], pad + i - w, 2 * w + 1)
        j = jnp.argmax(around)
        rho2.append(around[j])
        index.append(start + i - w + j)
    return jnp.stack(rho2), jnp.stack(index)


def search(fd, detectors, t_trigger, f_ref, bounds, window=WINDOW):
    """Find the loudest template of the bank in the data of an event.

    Args:
        fd: the data in the frequency domain (a ``gwsl.data.FrequencyData``).
        detectors: the names of the detectors.
        t_trigger: the trigger time relative to the start of the segment [s].
        f_ref: the reference frequency of the waveform [Hz].
        bounds: the ranges of the prior (a ``gwsl.prior.Bounds``), which set the range of the bank.
        window: the largest offset of the arrival time from the trigger time [s].

    Returns:
        A ``Trigger``.
    """
    bank = template_bank(bounds.M_c, bounds.q_min)
    rho2, arrival = (np.asarray(x) for x in matched_filter(fd, detectors, t_trigger, f_ref, window)(*bank))
    j = int(np.argmax(rho2.sum(axis=1)))
    return Trigger(float(bank[0][j]), float(bank[1][j]), float(bank[2][j]), float(np.sqrt(rho2[j].sum())),
                   {det: float(np.sqrt(rho2[j, i])) for i, det in enumerate(detectors)},
                   {det: float(arrival[j, i]) for i, det in enumerate(detectors)}, len(bank[0]))
